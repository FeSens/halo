#!/usr/bin/env python3
"""Build Stage 3 Multi-Turn Tool-Use RFT (SFT) and Pure On-Policy Turn-Level Offline GRPO datasets.

Consumes verified multi-turn trajectories harvested by:
  - `eval_hwe_rtl_agent.py` on `env_rl/train.jsonl` (Verilator `-Wall` verified)
  - `run_tournament_nemotron.py` on `auto-arch-tournament` (`verilator` + `cosim` + `riscv-formal` + `FPGA CoreMark`)
  - Optional replay slice from `scarionn/hwe-rl-halo-surgical-think-sft/train.jsonl` (`tools: null`)

Guarantees:
  - Strictly excludes any `rep6` / blind test tasks (zero leakage)
  - Strips dummy `"Finished: ..."` tool reply after `finish(...)` so every conversation ends on an
    assistant turn (training clean EOS on `finish`)
  - Validates every `tool_calls[*].function.arguments` parses as a JSON object (required by Nemotron Jinja)
  - Builds:
      1. `<out-rft-dir>/{train,validation}.jsonl` — pure positive verified multi-turn trajectories (zero negative-gradient risk)
      2. `<out-grpo-dir>/train.jsonl` — 100% pure on-policy turn-level Offline GRPO groups (`tools_field: tools`,
         single pure assistant turn per completion so zero tool-output tokens enter the policy gradient!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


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

    # Strip trailing tool messages (e.g. dummy "Finished: ..." response after finish() or max-turns cutoff)
    while cleaned and cleaned[-1].get("role") != "assistant":
        cleaned.pop()
    if len(cleaned) < 3 or cleaned[-1].get("role") != "assistant":
        return None
    # Verify assistant actually made at least one tool call
    if not any(m.get("role") == "assistant" and m.get("tool_calls") for m in cleaned):
        return None
    return cleaned


def _load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage 3 Tool-RFT and Turn-Level Pure On-Policy GRPO datasets.")
    ap.add_argument("--agent-trajs", type=Path, nargs="+", required=True, help="One or more eval_hwe_rtl_agent trajectories.jsonl files.")
    ap.add_argument("--tournament-trajs", type=Path, nargs="*", default=[], help="Optional run_tournament_nemotron trajectories.jsonl files.")
    ap.add_argument("--replay-surgical-think", type=Path, default=None, help="Optional surgical-think-sft/train.jsonl for 1-shot replay.")
    ap.add_argument("--replay-count", type=int, default=120)
    ap.add_argument("--out-rft-dir", type=Path, required=True)
    ap.add_argument("--out-grpo-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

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
    n_tourn_pass = 0
    n_tourn_cosim = 0
    n_tourn_formal = 0
    n_tourn_beat = 0

    # 1. Verified passing multi-turn Verilator agent trajectories (strictly non-rep6)
    for idx, r in enumerate(agent_rows):
        tid = str(r.get("task_id", f"agent_{idx}"))
        if "rep6" in tid.lower():
            continue
        if not (r.get("rtl_changed") and r.get("lint_passed")):
            continue
        diff_raw = r.get("diff") or ""
        if any(ln.startswith("+") and "lint_off" in ln.lower() for ln in diff_raw.splitlines()):
            continue
        cleaned = _clean_messages(r.get("messages") or [])
        if cleaned is None:
            continue
        diff_h = hashlib.sha256((r.get("diff") or "").encode("utf-8")).hexdigest()[:16]
        if (tid, diff_h) in seen_diff_key:
            continue
        seen_diff_key.add((tid, diff_h))
        n_agent_pass += 1
        # Check if trajectory actually encountered a Verilator error and self-repaired it!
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
        # Oversample genuine Verilator self-repair trajectories 2x (highest leverage!)
        copies = 2 if had_verilator_err else 1
        for c in range(copies):
            rcopy = dict(rec)
            if c > 0:
                rcopy["id"] = f"{rec['id']}::dup{c}"
            rft_by_task[tid].append(rcopy)

    # 2. Live `auto-arch-tournament` trajectories passing lint / cosim / formal / fpga / beat_champion
    gate_copies = {
        "lint_passed": 1,
        "cosim_passed": 3,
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

    # Split RFT into train (92%) and validation (8%) by task_id (zero task overlap between train/val)
    task_ids = sorted(rft_by_task.keys())
    rng.shuffle(task_ids)
    n_val_tasks = max(4, int(round(len(task_ids) * 0.08)))
    val_tids = set(task_ids[:n_val_tasks])
    rft_train: list[dict[str, Any]] = []
    rft_val: list[dict[str, Any]] = []
    for tid in task_ids:
        if tid in val_tids:
            # Keep only 1 copy per task in validation
            rft_val.append(rft_by_task[tid][0])
        else:
            rft_train.extend(rft_by_task[tid])

    # 3. Optional replay slice from surgical-think-sft (with tools=None) to retain 1-shot diff skill
    n_replay = 0
    if args.replay_surgical_think and args.replay_surgical_think.exists() and args.replay_count > 0:
        surg_all = [
            r for r in _load_jsonl(args.replay_surgical_think)
            if "rep6" not in str(r.get("id", "")).lower() and "=== rtl/" in (r["prompt"][-2].get("content") or "")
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

    # 4. Build 100% Pure On-Policy Turn-Level Offline GRPO groups (Turn 1 decision point + shared-prefix branches)
    # Every completion is a SINGLE assistant turn -> ZERO tool-output tokens in policy gradient!
    by_prompt_prefix: dict[str, dict[str, Any]] = {}
    for src_name, rows in (("agent", agent_rows), ("tournament", tourn_rows)):
        for r in rows:
            tid = str(r.get("task_id", f"{src_name}_r{r.get('round', 0)}"))
            if "rep6" in tid.lower():
                continue
            cleaned = _clean_messages(r.get("messages") or [])
            if cleaned is None or len(cleaned) < 3:
                continue
            rw = float(r.get("reward") or 0.0)
            tools_str = r.get("tools")
            # Extract Turn-1 decision point: prompt=[sys, usr], completion=[asst_0]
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

    grpo_rows: list[dict[str, Any]] = []
    for grp in by_prompt_prefix.values():
        rws = grp["rewards"]
        if len(rws) >= 2 and len(set(rws)) > 1:
            grpo_rows.append(grp)
    grpo_rows.sort(key=lambda x: x["task_id"])

    args.out_grpo_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_grpo_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        for row in grpo_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "agent_trajs_total": len(agent_rows),
        "agent_unique_passes": n_agent_pass,
        "agent_self_repaired_passes": n_agent_repaired,
        "tournament_trajs_total": len(tourn_rows),
        "tournament_lint_plus_passes": n_tourn_pass,
        "tournament_cosim_passes": n_tourn_cosim,
        "tournament_formal_passes": n_tourn_formal,
        "tournament_beat_champion": n_tourn_beat,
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
