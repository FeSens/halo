#!/usr/bin/env python3
"""Build Stage 3 Multi-Turn Tool-Use RFT (SFT) and Pure On-Policy Turn-Level Offline GRPO datasets.

Combines three 100%-verified, zero-`lint_off`-hack, zero-`rep6`-leakage sources:
  1. Pure on-policy multi-turn Verilator agent passes harvested from `ckpt-126` on `env_rl/train.jsonl`
     (oversampling genuine multi-turn Verilator self-repair trajectories!).
  2. Live `auto-arch-tournament` trajectories passing Verilator + Cosim + riscv-formal + FPGA CoreMark
     (strictly rejecting any `verilator lint_off` pragma hack).
  3. Grounded multi-turn tool trajectories synthesized deterministically from verified RV32IM
     `surgical-think-sft/train.jsonl` rows: every synthesized trajectory executes live through
     `_exec_tool` (`read_rtl` -> `edit_rtl` per hunk -> `run_verilator()` PASS -> `finish`),
     preserving the row's grounded Nemotron `<think>` trace while enforcing zero `lint_off` pragmas
     and live `verilator --lint-only -Wall` clean verification.

Outputs:
  - `<out-rft-dir>/{train,validation}.jsonl`: pure positive verified multi-turn trajectories
    (`tools_field: tools`, `interleaved_thinking: true`, ends on assistant `finish` tool call)
  - `<out-grpo-dir>/train.jsonl`: 100% pure on-policy turn-level Offline GRPO groups
    (single pure assistant turn per completion -> zero tool-output tokens in loss)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval_hwe_rtl import extract_unified_diff
from eval_hwe_rtl_agent import (
    AGENT_SYSTEM_PROMPT,
    RTL_AGENT_TOOLS,
    _exec_tool,
    added_lint_off_pragma,
    has_nontrivial_rtl_change,
    run_verilator_on_dict,
)

_TRAILING_INSTR_RE = re.compile(r"\n\nRespond with a concise plan[\s\S]*$", re.I)


def _parse_rtl_blocks(text: str) -> tuple[str, dict[str, str]]:
    clean = _TRAILING_INSTR_RE.sub("", text)
    m = re.search(r"^=== rtl/", clean, re.M)
    header = clean[: m.start()].strip() if m else ""
    parts = re.split(r"^=== (rtl/\S+) ===\n", clean, flags=re.M)
    if len(parts) < 3:
        return header, {}
    rtl = {parts[i]: parts[i + 1].rstrip("\n") + "\n" for i in range(1, len(parts), 2)}
    return header, rtl


def _parse_diff_hunks(diff_text: str) -> list[tuple[str, int, str, str]]:
    """Parse unified diff into (rtl_path, approx_start_line, old_block, new_block) tuples."""
    hunks: list[tuple[str, int, str, str]] = []
    cur_file: str | None = None
    cur_start = 1
    old_lines: list[str] | None = None
    new_lines: list[str] | None = None

    def flush() -> None:
        nonlocal old_lines, new_lines
        if cur_file and old_lines is not None and new_lines is not None:
            o = "\n".join(old_lines)
            n = "\n".join(new_lines)
            if o.strip() and o != n:
                hunks.append((cur_file, cur_start, o, n))
        old_lines = None
        new_lines = None

    for ln in diff_text.splitlines():
        if ln.startswith("diff --git "):
            flush()
            m = re.match(r"^diff --git a/\S+ b/(rtl/\S+)", ln)
            cur_file = m.group(1) if m else None
        elif ln.startswith("+++ b/"):
            p = ln[len("+++ b/") :].strip()
            if p.startswith("rtl/"):
                cur_file = p
        elif ln.startswith("@@"):
            flush()
            m = re.match(r"^@@ -(\d+)", ln)
            cur_start = int(m.group(1)) if m else 1
            old_lines = []
            new_lines = []
        elif old_lines is not None and new_lines is not None:
            if ln.startswith("-"):
                old_lines.append(ln[1:])
            elif ln.startswith("+"):
                new_lines.append(ln[1:])
            elif ln.startswith(" "):
                old_lines.append(ln[1:])
                new_lines.append(ln[1:])
            elif ln == "":
                old_lines.append("")
                new_lines.append("")
    flush()
    return hunks


def _synthesize_verified_tool_trajectory(
    row: dict[str, Any],
    tools_json_str: str,
) -> dict[str, Any] | None:
    """Convert a verified RV32IM surgical-think SFT row into a live-verified multi-turn tool trajectory."""
    rid = str(row.get("id", ""))
    if "rep6" in rid.lower() or "::dup" in rid:
        return None
    conv = row.get("prompt") or []
    if len(conv) < 2:
        return None
    usr = conv[-2].get("content") or ""
    asst = conv[-1]
    if "=== rtl/" not in usr or "rep6" in usr.lower():
        return None
    diff_txt = extract_unified_diff(asst.get("content") or "")
    if not diff_txt:
        return None
    if any(ln.startswith("+") and "lint_off" in ln.lower() for ln in diff_txt.splitlines()):
        return None

    header, orig_rtl = _parse_rtl_blocks(usr)
    if len(orig_rtl) < 5 or not header:
        return None
    hunks = _parse_diff_hunks(diff_txt)
    if not (1 <= len(hunks) <= 6):
        return None

    cur_rtl = dict(orig_rtl)
    manifest = "\n".join(f"- `{fn}` ({len(body.splitlines())} lines)" for fn, body in sorted(orig_rtl.items()))
    user_msg = (
        f"{header}\n\n"
        "### Available RTL Files (`rtl/*.sv`)\n"
        f"{manifest}\n\n"
        "Use `read_rtl` / `search_rtl` to inspect the relevant file(s), apply a clean surgical edit with "
        "`edit_rtl`, verify with `run_verilator()` until it returns PASS, then call `finish`."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    # Turn 1: Read each touched file window cleanly via _exec_tool
    touched_ranges: dict[str, tuple[int, int]] = {}
    for fn, start_ln, old_blk, _ in hunks:
        if fn not in cur_rtl:
            return None
        lo = max(1, start_ln - 25)
        hi = start_ln + len(old_blk.splitlines()) + 35
        if fn in touched_ranges:
            prev_lo, prev_hi = touched_ranges[fn]
            touched_ranges[fn] = (min(prev_lo, lo), max(prev_hi, hi))
        else:
            touched_ranges[fn] = (lo, hi)

    read_tcs = []
    for idx, (fn, (lo, hi)) in enumerate(touched_ranges.items()):
        if hi - lo > 220:
            lo = max(1, lo)
            hi = lo + 220
        read_tcs.append(
            {
                "id": f"call_read_{idx}",
                "type": "function",
                "function": {
                    "name": "read_rtl",
                    "arguments": json.dumps({"path": fn, "start_line": lo, "end_line": hi}, ensure_ascii=False),
                },
            }
        )
    files_list_str = ", ".join(f"`{f}`" for f in touched_ranges)
    messages.append(
        {
            "role": "assistant",
            "reasoning_content": f"Let me inspect {files_list_str} first to read the exact lines and signal declarations before making a minimal surgical RTL edit.",
            "content": "",
            "tool_calls": read_tcs,
        }
    )
    for tc in read_tcs:
        args_d = json.loads(tc["function"]["arguments"])
        out, _ = _exec_tool("read_rtl", args_d, cur_rtl, orig_rtl)
        if out.startswith("ERROR:"):
            return None
        messages.append({"role": "tool", "tool_call_id": tc["id"], "name": "read_rtl", "content": out})

    # Turn 2: Grounded Nemotron <think> trace + exact surgical edit_rtl calls (live-verified!)
    think_trace = (asst.get("reasoning_content") or "").strip()
    if not think_trace:
        think_trace = f"I have inspected {files_list_str}. Now I will apply the minimal surgical RTL change while preserving top-level core I/O, RVFI contracts, and Verilator -Wall hygiene."
    edit_tcs = []
    edit_tool_outs = []
    for idx, (fn, _, old_blk, new_blk) in enumerate(hunks):
        args_d = {"path": fn, "old_text": old_blk, "new_text": new_blk}
        out, meta = _exec_tool("edit_rtl", args_d, cur_rtl, orig_rtl)
        if not meta["edited"] or out.startswith("ERROR:"):
            return None
        tc_id = f"call_edit_{idx}"
        edit_tcs.append(
            {
                "id": tc_id,
                "type": "function",
                "function": {"name": "edit_rtl", "arguments": json.dumps(args_d, ensure_ascii=False)},
            }
        )
        edit_tool_outs.append((tc_id, out))

    messages.append(
        {
            "role": "assistant",
            "reasoning_content": think_trace,
            "content": "",
            "tool_calls": edit_tcs,
        }
    )
    for tc_id, out in edit_tool_outs:
        messages.append({"role": "tool", "tool_call_id": tc_id, "name": "edit_rtl", "content": out})

    # Turn 3: Run Verilator LIVE — must PASS cleanly with zero lint_off pragmas and real RTL change!
    if added_lint_off_pragma(orig_rtl, cur_rtl) or not has_nontrivial_rtl_change(orig_rtl, cur_rtl):
        return None
    v_ok, v_out = run_verilator_on_dict(cur_rtl)
    if not v_ok:
        return None
    messages.append(
        {
            "role": "assistant",
            "reasoning_content": "Now let me run `run_verilator()` to verify that `verilator --lint-only -Wall` passes with zero errors and zero warnings.",
            "content": "",
            "tool_calls": [{"id": "call_verilator_0", "type": "function", "function": {"name": "run_verilator", "arguments": "{}"}}],
        }
    )
    messages.append({"role": "tool", "tool_call_id": "call_verilator_0", "name": "run_verilator", "content": v_out})

    # Turn 4: Clean finish() tool call (ends on assistant turn for exact EOS!)
    first_sent = think_trace.splitlines()[0].strip()[:220]
    summary_txt = f"Applied verified surgical RTL update to {', '.join(touched_ranges.keys())} passing Verilator -Wall clean. {first_sent}"
    messages.append(
        {
            "role": "assistant",
            "reasoning_content": "Verilator `-Wall` passed with zero errors and zero warnings, and the RTL edit is minimal and verified. Ready to finish.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_finish_0",
                    "type": "function",
                    "function": {"name": "finish", "arguments": json.dumps({"summary": summary_txt}, ensure_ascii=False)},
                }
            ],
        }
    )

    return {
        "id": f"tool_rft::synth_surgical::{rid}",
        "source": "synth_surgical_verilator_clean",
        "tools": tools_json_str,
        "prompt": messages,
    }


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Validate and clean a multi-turn trajectory so it ends on an assistant turn with valid JSON tool args."""
    if not messages or len(messages) < 3:
        return None
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, str) and "[API_ERROR:" in content:
            return None
        nm: dict[str, Any] = {"role": role, "content": content if isinstance(content, str) else ""}
        if role == "assistant":
            rc = m.get("reasoning_content")
            if isinstance(rc, str) and rc.strip():
                nm["reasoning_content"] = rc
            tcs = m.get("tool_calls")
            if tcs:
                norm_tcs = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    name = fn.get("name")
                    raw_args = fn.get("arguments")
                    if not name:
                        return None
                    if isinstance(raw_args, dict):
                        arg_obj = raw_args
                    elif isinstance(raw_args, str):
                        try:
                            arg_obj = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            return None
                        if not isinstance(arg_obj, dict):
                            return None
                    else:
                        return None
                    norm_tcs.append(
                        {
                            "id": tc.get("id") or f"call_{len(norm_tcs)}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arg_obj, ensure_ascii=False)},
                        }
                    )
                nm["tool_calls"] = norm_tcs
        elif role == "tool":
            if m.get("tool_call_id"):
                nm["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                nm["name"] = m["name"]
        cleaned.append(nm)

    while cleaned and cleaned[-1].get("role") != "assistant":
        cleaned.pop()
    if len(cleaned) < 3 or cleaned[-1].get("role") != "assistant":
        return None
    if not any(m.get("role") == "assistant" and m.get("tool_calls") for m in cleaned):
        return None
    return cleaned


def _load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage 3 Tool-RFT and Turn-Level Pure On-Policy GRPO datasets.")
    ap.add_argument("--agent-trajs", type=Path, nargs="*", default=[], help="eval_hwe_rtl_agent trajectories.jsonl files.")
    ap.add_argument("--tournament-trajs", type=Path, nargs="*", default=[], help="run_tournament_nemotron trajectories.jsonl files.")
    ap.add_argument("--convert-surgical-think", type=Path, default=None, help="Convert verified RV32IM surgical-think-sft rows into live-verified multi-turn tool trajectories.")
    ap.add_argument("--replay-surgical-think", type=Path, default=None, help="Optional 1-shot surgical-think replay slice (tools=null).")
    ap.add_argument("--replay-count", type=int, default=80)
    ap.add_argument("--out-rft-dir", type=Path, required=True)
    ap.add_argument("--out-grpo-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tools_json_str = json.dumps(RTL_AGENT_TOOLS, ensure_ascii=False)

    agent_rows: list[dict[str, Any]] = []
    for p in args.agent_trajs:
        agent_rows.extend(_load_jsonl(p))
    tourn_rows: list[dict[str, Any]] = []
    for p in args.tournament_trajs:
        tourn_rows.extend(_load_jsonl(p))

    rft_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_diff_key: set[tuple[str, str]] = set()
    n_agent_pass = 0
    n_agent_repaired = 0
    n_agent_dropped_lint_off = 0
    n_tourn_pass = 0
    n_tourn_cosim = 0
    n_tourn_formal = 0
    n_tourn_beat = 0
    n_synth_checked = 0
    n_synth_passed = 0

    # 1. Pure on-policy multi-turn Verilator agent passes (strictly non-rep6, zero lint_off)
    for idx, r in enumerate(agent_rows):
        tid = str(r.get("task_id", f"agent_{idx}"))
        if "rep6" in tid.lower():
            continue
        if not (r.get("rtl_changed") and r.get("lint_passed")):
            continue
        diff_raw = r.get("diff") or ""
        if any(ln.startswith("+") and "lint_off" in ln.lower() for ln in diff_raw.splitlines()):
            n_agent_dropped_lint_off += 1
            continue
        cleaned = _clean_messages(r.get("messages") or [])
        if cleaned is None:
            continue
        diff_h = hashlib.sha256(diff_raw.encode("utf-8")).hexdigest()[:16]
        if (tid, diff_h) in seen_diff_key:
            continue
        seen_diff_key.add((tid, diff_h))
        n_agent_pass += 1
        had_verilator_err = any(
            m.get("role") == "tool" and m.get("name") == "run_verilator" and not str(m.get("content", "")).startswith("PASS")
            for m in cleaned
        )
        if had_verilator_err:
            n_agent_repaired += 1
        rec = {
            "id": f"tool_rft::agent::{tid}::s{r.get('seed', 0)}::{diff_h[:8]}",
            "source": "agent_repaired_pass" if had_verilator_err else "agent_first_pass",
            "tools": r.get("tools"),
            "prompt": cleaned,
        }
        # Oversample genuine pure on-policy passes (especially Verilator self-repairs!)
        copies = 4 if had_verilator_err else 2
        for c in range(copies):
            rcopy = dict(rec)
            if c > 0:
                rcopy["id"] = f"{rec['id']}::dup{c}"
            rft_by_task[tid].append(rcopy)

    # 2. Live `auto-arch-tournament` trajectories passing lint / cosim / formal / fpga / beat_champion (zero lint_off!)
    gate_copies = {
        "lint_passed": 2,
        "cosim_passed": 4,
        "formal_passed": 5,
        "fpga_passed": 6,
        "beat_champion": 8,
    }
    for idx, r in enumerate(tourn_rows):
        gate = str(r.get("gate") or "")
        if gate not in gate_copies:
            continue
        diff_raw = r.get("diff") or ""
        if any(ln.startswith("+") and "lint_off" in ln.lower() for ln in diff_raw.splitlines()):
            continue
        cleaned = _clean_messages(r.get("messages") or [])
        if cleaned is None:
            continue
        n_tourn_pass += 1
        if r.get("cosim_passed"):
            n_tourn_cosim += 1
        if r.get("formal_passed"):
            n_tourn_formal += 1
        if r.get("beat_champion"):
            n_tourn_beat += 1
        tid = f"tournament::r{r.get('round', 0)}s{r.get('slot', idx)}::{r.get('category', 'opt')}"
        rec = {
            "id": f"tool_rft::{tid}::{gate}",
            "source": f"tournament_{gate}",
            "tools": r.get("tools"),
            "prompt": cleaned,
        }
        for c in range(gate_copies[gate]):
            rcopy = dict(rec)
            if c > 0:
                rcopy["id"] = f"{rec['id']}::dup{c}"
            rft_by_task[tid].append(rcopy)

    # 3. Synthesize live-Verilator-verified multi-turn tool trajectories from surgical-think-sft RV32IM rows
    if args.convert_surgical_think and args.convert_surgical_think.exists():
        for row in _load_jsonl(args.convert_surgical_think):
            usr = (row.get("prompt") or [{}])[-2].get("content") or ""
            if "=== rtl/" not in usr:
                continue
            n_synth_checked += 1
            syn = _synthesize_verified_tool_trajectory(row, tools_json_str)
            if syn is None:
                continue
            n_synth_passed += 1
            rft_by_task[f"synth::{syn['id']}"].append(syn)

    # Split RFT into train (92%) and validation (8%) by task_id (zero overlap)
    task_ids = sorted(rft_by_task.keys())
    rng.shuffle(task_ids)
    n_val_tasks = max(6, int(round(len(task_ids) * 0.08)))
    val_tids = set(task_ids[:n_val_tasks])
    rft_train: list[dict[str, Any]] = []
    rft_val: list[dict[str, Any]] = []
    for tid in task_ids:
        if tid in val_tids:
            rft_val.append(rft_by_task[tid][0])
        else:
            rft_train.extend(rft_by_task[tid])

    # 4. Optional replay slice from 1-shot surgical-think-sft (`tools: null`) to keep 1-shot skill intact
    n_replay = 0
    if args.replay_surgical_think and args.replay_surgical_think.exists() and args.replay_count > 0:
        surg_all = [
            r for r in _load_jsonl(args.replay_surgical_think)
            if "rep6" not in str(r.get("id", "")).lower()
            and "::dup" not in str(r.get("id", ""))
            and "=== rtl/" in (r["prompt"][-2].get("content") or "")
        ]
        rng.shuffle(surg_all)
        for r in surg_all[: args.replay_count]:
            rft_train.append(
                {
                    "id": f"replay::{r.get('id', n_replay)}",
                    "source": "surgical_think_replay",
                    "tools": None,
                    "prompt": r["prompt"],
                }
            )
            n_replay += 1

    rng.shuffle(rft_train)
    args.out_rft_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_rft_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for row in rft_train:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out_rft_dir / "validation.jsonl").open("w", encoding="utf-8") as fh:
        for row in rft_val:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 5. Pure On-Policy Turn-1 Offline GRPO groups (zero tool-output tokens in loss, lint_off penalized to 0.0)
    by_prompt_prefix: dict[str, dict[str, Any]] = {}
    for src_name, rows in (("agent", agent_rows), ("tournament", tourn_rows)):
        for r in rows:
            tid = str(r.get("task_id", f"{src_name}_r{r.get('round', 0)}"))
            if "rep6" in tid.lower():
                continue
            cleaned = _clean_messages(r.get("messages") or [])
            if cleaned is None or len(cleaned) < 3:
                continue
            diff_raw = r.get("diff") or ""
            rw = float(r.get("reward") or 0.0)
            if any(ln.startswith("+") and "lint_off" in ln.lower() for ln in diff_raw.splitlines()):
                rw = 0.0
            tools_str = r.get("tools")
            prompt_msgs = cleaned[:2]
            first_asst = cleaned[2]
            if first_asst.get("role") != "assistant":
                continue
            pkey = hashlib.sha256((json.dumps(prompt_msgs, sort_keys=True) + str(tools_str)).encode("utf-8")).hexdigest()[:24]
            grp = by_prompt_prefix.setdefault(
                pkey,
                {"task_id": tid, "prompt": prompt_msgs, "tools": tools_str, "completions": [], "rewards": []},
            )
            grp["completions"].append([first_asst])
            grp["rewards"].append(rw)

    grpo_rows = [g for g in by_prompt_prefix.values() if len(g["rewards"]) >= 2 and len(set(g["rewards"])) > 1]
    grpo_rows.sort(key=lambda x: x["task_id"])

    args.out_grpo_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_grpo_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for row in grpo_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "agent_trajs_total": len(agent_rows),
        "agent_unique_passes": n_agent_pass,
        "agent_self_repaired_passes": n_agent_repaired,
        "agent_dropped_lint_off": n_agent_dropped_lint_off,
        "tournament_trajs_total": len(tourn_rows),
        "tournament_clean_passes": n_tourn_pass,
        "tournament_cosim_passes": n_tourn_cosim,
        "tournament_formal_passes": n_tourn_formal,
        "tournament_beat_champion": n_tourn_beat,
        "synth_surgical_checked": n_synth_checked,
        "synth_surgical_live_verilator_passed": n_synth_passed,
        "surgical_think_replay_rows": n_replay,
        "rft_train_rows": len(rft_train),
        "rft_val_rows": len(rft_val),
        "grpo_turn1_non_degenerate_groups": len(grpo_rows),
        "grpo_turn1_pass_groups": sum(1 for g in grpo_rows if max(g["rewards"]) >= 0.85),
        "grpo_turn1_total_completions": sum(len(g["completions"]) for g in grpo_rows),
        "grpo_turn1_mean_reward": round(statistics.fmean(rw for g in grpo_rows for rw in g["rewards"]), 4) if grpo_rows else 0.0,
    }
    (args.out_rft_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out_grpo_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[build_tool_datasets] SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
