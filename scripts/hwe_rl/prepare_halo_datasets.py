#!/usr/bin/env python3
"""Format the HWE-RL corpus into Halo-native SFT, DPO, Offline GRPO, and Env-RL datasets.

Outputs clean train/validation/test JSONL splits under --out-dir (kept outside the git repo)
ready to upload to HuggingFace Hub (`hf upload`) and train directly with Halo 1.3.0 on
openai/gpt-oss-20b (`jinja-templates/gpt-oss/gpt-oss-harmony.jinja`).

Key guarantees:
  - Strict run_id split isolation (zero train/val/test overlap).
  - Smart RTL context budgeting: modified/key files stay 100% verbatim; untouched auxiliary
    files condense to module port declarations only when needed to stay under --max-tokens,
    preventing TRL DPO keep_start truncation from clipping chosen/rejected completions.
  - Non-empty assistant replies enforced on all DPO and Offline GRPO rows (matches Halo's
    preference filter contract).
  - Includes both `optimize` (evolutionary RTL states) and `repair` (real broken-log -> fix)
    tasks in the multi-turn Environmental GRPO split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SEED = 20261201
CHARS_PER_TOKEN_CONSERVATIVE = 3.2

HWE_RTL_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the isolated CPU workspace (e.g. verilator --lint-only, bash formal/run_all.sh, make cosim, make timing).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to execute."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace an exact string in an RTL or unit-test file under cores/bench/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to file under cores/bench/rtl/ or cores/bench/test/."},
                    "old_string": {"type": "string", "description": "Exact existing snippet to replace."},
                    "new_string": {"type": "string", "description": "Replacement snippet."},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a SystemVerilog file under cores/bench/rtl/ or a unit test under cores/bench/test/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Record a multi-file patch touching SystemVerilog files in cores/bench/rtl/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "changes": {
                        "type": "array",
                        "description": "List of file path updates.",
                        "items": {"type": "object"},
                    }
                },
                "required": ["changes"],
            },
        },
    },
]

_MODULE_HEADER_RE = re.compile(r"(?:module|package)\s+\w+[\s\S]*?;", re.M)
_FILE_BLOCK_RE = re.compile(r"(=== (rtl/[^\s=]+) ===\n)([\s\S]*?)(?=\n\n=== rtl/|\Z)")
_DIFF_FILE_RE = re.compile(r"^diff --git a/(rtl/\S+) b/(rtl/\S+)", re.M)
_SPLIT_TO_HF = {"train": "train", "val": "validation", "test": "test"}


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN_CONSERVATIVE) + 1


def summarize_sv_to_interface(content: str, max_chars: int = 1200) -> str:
    """Extract SystemVerilog module/package interface header when context-budgeting untouched files."""
    m = _MODULE_HEADER_RE.search(content)
    if m and len(m.group(0)) <= max_chars:
        return m.group(0).strip() + "\n  // ... (implementation body omitted for context budget; untouched by patch)\nendmodule"
    head = content[:max_chars].rstrip()
    return head + "\n// ... (truncated untouched file for context budget)"


def budget_rtl_prompt(user_prompt: str, keep_files: set[str], max_prompt_chars: int) -> str:
    """Keep all touched/key RTL files verbatim; condense untouched auxiliary files only if over budget."""
    if len(user_prompt) <= max_prompt_chars:
        return user_prompt

    always_keep = keep_files | {"rtl/core.sv", "rtl/core_pkg.sv"}
    matches = list(_FILE_BLOCK_RE.finditer(user_prompt))
    if not matches:
        return user_prompt[:max_prompt_chars]

    # Pass 1: condense untouched auxiliary files (outside always_keep)
    rebuilt: list[str] = []
    pos = 0
    for m in matches:
        rebuilt.append(user_prompt[pos:m.start()])
        header, fname, body = m.group(1), m.group(2), m.group(3)
        if fname in always_keep:
            rebuilt.append(m.group(0))
        else:
            rebuilt.append(header + summarize_sv_to_interface(body))
        pos = m.end()
    rebuilt.append(user_prompt[pos:])
    out = "".join(rebuilt)
    if len(out) <= max_prompt_chars:
        return out

    # Pass 2: also condense core.sv / core_pkg.sv if they weren't directly touched
    rebuilt = []
    pos = 0
    for m in _FILE_BLOCK_RE.finditer(out):
        rebuilt.append(out[pos:m.start()])
        header, fname, body = m.group(1), m.group(2), m.group(3)
        if fname in keep_files:
            rebuilt.append(m.group(0))
        else:
            rebuilt.append(header + summarize_sv_to_interface(body, max_chars=700))
        pos = m.end()
    rebuilt.append(out[pos:])
    return "".join(rebuilt)


def extract_touched_files(text: str) -> set[str]:
    touched: set[str] = set()
    for a, b in _DIFF_FILE_RE.findall(text):
        touched.add(a)
        touched.add(b)
    return touched


def normalize_messages_for_harmony(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI messages to strict Halo / gpt-oss-harmony.jinja schema.

    Ensures:
      - `content` is always a string (never None on plain assistant turns).
      - `reasoning` maps to `thinking` (what gpt-oss-harmony.jinja renders into `<|channel|>analysis`).
      - Valid non-empty `tool_calls` keep `type: "function"` and JSON-string `arguments`.
      - Drops trailing empty assistant turns that would trip Halo's preference filter.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        rec: dict[str, Any] = {"role": role}
        content = m.get("content")
        tcalls = m.get("tool_calls")

        if role == "assistant":
            if m.get("reasoning"):
                rec["thinking"] = str(m["reasoning"])
            if tcalls:
                norm_calls = []
                for tc in tcalls:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments", "{}")
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    norm_calls.append({
                        "id": tc.get("id") or f"call_{len(norm_calls)}",
                        "type": "function",
                        "function": {"name": fn.get("name") or "bash", "arguments": args},
                    })
                rec["tool_calls"] = norm_calls
                rec["content"] = str(content) if content else ""
            else:
                txt = (str(content) if content is not None else "").strip()
                if not txt:
                    continue
                rec["content"] = txt
        elif role == "tool":
            rec["tool_call_id"] = m.get("tool_call_id") or ""
            rec["name"] = m.get("name") or "bash"
            rec["content"] = str(content or "")
        else:
            rec["content"] = str(content or "")
        out.append(rec)

    # Guarantee final turn for preference completions has non-empty content or tool_calls
    while out and out[-1]["role"] == "assistant" and not out[-1].get("content") and not out[-1].get("tool_calls"):
        out.pop()
    return out


def ensure_non_empty_final_assistant(messages: list[dict[str, Any]], fallback_summary: str) -> list[dict[str, Any]]:
    """Ensure a trajectory ends with an assistant turn carrying non-empty text (required by Halo DPO/SFT)."""
    norm = normalize_messages_for_harmony(messages)
    if not norm:
        return [{"role": "assistant", "content": fallback_summary}]
    if norm[-1]["role"] != "assistant":
        norm.append({"role": "assistant", "content": fallback_summary})
    elif not norm[-1].get("content") and not norm[-1].get("tool_calls"):
        norm[-1]["content"] = fallback_summary
    return norm


def trim_trajectory_to_budget(
    messages: list[dict[str, Any]],
    max_chars: int,
    fallback_summary: str,
) -> list[dict[str, Any]]:
    """Keep opening turns + final debugging/verification turns if a multi-turn trajectory exceeds budget."""
    norm = ensure_non_empty_final_assistant(messages, fallback_summary)
    total = sum(len(json.dumps(m, ensure_ascii=False)) for m in norm)
    if total <= max_chars:
        return norm

    # Shrink oversized tool outputs first while keeping assistant tool_calls verbatim
    shrunk = []
    for m in norm:
        mc = dict(m)
        if mc["role"] == "tool" and len(mc.get("content", "")) > 1200:
            c = mc["content"]
            mc["content"] = c[:700] + "\n...[trimmed]...\n" + c[-400:]
        shrunk.append(mc)
    total = sum(len(json.dumps(m, ensure_ascii=False)) for m in shrunk)
    if total <= max_chars:
        return shrunk

    # If still over budget, retain the tail turns (verification & final edits) preserving tool_call/tool pairs
    kept: list[dict[str, Any]] = []
    acc = 0
    for m in reversed(shrunk):
        sz = len(json.dumps(m, ensure_ascii=False))
        if acc + sz > max_chars and len(kept) >= 2:
            break
        kept.append(m)
        acc += sz
    kept.reverse()
    # Drop orphan leading `tool` messages without preceding assistant tool_call
    while kept and kept[0]["role"] == "tool":
        kept.pop(0)
    return ensure_non_empty_final_assistant(kept, fallback_summary)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    nbytes = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            b = line.encode("utf-8")
            h.update(b)
            nbytes += len(b)
    return {"rows": len(rows), "bytes": nbytes, "sha256": h.hexdigest()}


def build_halo_datasets(hwe_rl_dir: Path, out_dir: Path, max_seq_tokens: int = 28000) -> None:
    rng = random.Random(SEED)
    max_chars_total = int(max_seq_tokens * CHARS_PER_TOKEN_CONSERVATIVE)
    print(f"[prepare_halo] Reading {hwe_rl_dir} -> {out_dir} (budget ~{max_seq_tokens} tok / {max_chars_total:,} chars)")

    # Load RTL snapshots for Env-RL tasks
    snapshots: dict[str, dict[str, str]] = {}
    for row in read_jsonl(hwe_rl_dir / "data/raw_normalized/rtl_snapshots.jsonl"):
        snapshots[row["rtl_sha256"]] = row["files"]

    slots_by_id: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(hwe_rl_dir / "data/raw_normalized/slots.jsonl"):
        slots_by_id[row["slot_id"]] = row

    # =========================================================================
    # 1. HALO SFT (`prompt` + `tools` columns, multi-skill mix)
    # =========================================================================
    sft_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add_sft_plain(src_rel: str, skill: str, include_tiers: set[str]) -> int:
        added = 0
        for r in read_jsonl(hwe_rl_dir / src_rel):
            if r["tier"] not in include_tiers:
                continue
            sp = _SPLIT_TO_HF[r["split"]]
            msgs = r["messages"]
            sys_c = msgs[0]["content"]
            usr_c = msgs[1]["content"]
            asst_c = msgs[2]["content"]
            touched = extract_touched_files(asst_c)
            usr_budget = max(8000, max_chars_total - len(sys_c) - len(asst_c) - 1024)
            usr_c = budget_rtl_prompt(usr_c, touched, usr_budget)
            conv = normalize_messages_for_harmony([
                {"role": "system", "content": sys_c},
                {"role": "user", "content": usr_c},
                {"role": "assistant", "content": asst_c},
            ])
            if len(conv) < 3 or estimate_tokens(json.dumps(conv)) > max_seq_tokens + 2000:
                continue
            sft_by_split[sp].append({
                "id": r["id"],
                "skill": skill,
                "tier": r["tier"],
                "run_id": r["run_id"],
                "round_id": r.get("round_id", 0),
                "prompt": json.dumps(conv, ensure_ascii=False),
                "tools": None,
            })
            added += 1
        return added

    n_code = _add_sft_plain("data/sft/implementation_code_sft.jsonl", "rtl_code", {"tier1_v2", "tier2_v1", "tier3_standalone"})
    n_hyp = _add_sft_plain("data/sft/hypothesis_sft.jsonl", "hypothesis", {"tier1_v2", "tier2_v1", "tier3_standalone"})
    n_scribe = _add_sft_plain("data/sft/scribe_sft.jsonl", "scribe", {"tier1_v2", "tier2_v1"})

    # Multi-turn tool-use trajectories (Tier 1 V2 + V1 Opus)
    n_traj = 0
    for r in read_jsonl(hwe_rl_dir / "data/sft/implementation_trajectory_sft.jsonl"):
        sp = _SPLIT_TO_HF[r["split"]]
        msgs = r["messages"]
        sys_c = msgs[0]["content"]
        usr_c = msgs[1]["content"]
        tail_msgs = msgs[2:]
        slot = slots_by_id.get(r["slot_id"], {})
        touched = set((slot.get("diff_stats") or {}).get("files_touched") or [])
        usr_c = budget_rtl_prompt(usr_c, touched, max_prompt_chars=int(max_chars_total * 0.45))
        fallback = f"Completed RTL implementation ({r.get('outcome_fine', 'accepted')}, delta={r.get('delta_pct')}%)."
        trimmed_tail = trim_trajectory_to_budget(tail_msgs, max_chars=int(max_chars_total * 0.50), fallback_summary=fallback)
        conv = [
            {"role": "system", "content": sys_c},
            {"role": "user", "content": usr_c},
            *trimmed_tail,
        ]
        if estimate_tokens(json.dumps(conv)) > max_seq_tokens + 2500:
            continue
        sft_by_split[sp].append({
            "id": r["id"],
            "skill": "agentic_trajectory",
            "tier": r["tier"],
            "run_id": r["run_id"],
            "round_id": r.get("round_id", 0),
            "prompt": json.dumps(conv, ensure_ascii=False),
            "tools": json.dumps(HWE_RTL_TOOLS_SCHEMA, ensure_ascii=False),
        })
        n_traj += 1

    print(f"  SFT rows assembled: code={n_code}, hyp={n_hyp}, scribe={n_scribe}, traj={n_traj}")

    # =========================================================================
    # 2. HALO DPO (`prompt`, `chosen`, `rejected` — strictly budgeted so ZERO completions clip!)
    # =========================================================================
    dpo_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dpo_code_only_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add_dpo_source(src_rel: str, family: str, only_gold: bool = False, upweight_hard_neg: bool = False) -> int:
        added = 0
        for r in read_jsonl(hwe_rl_dir / src_rel):
            if r["tier"] != "tier1_v2":
                continue
            if only_gold and r.get("code_fidelity") != "gold_exact":
                continue
            sp = _SPLIT_TO_HF[r["split"]]
            p_msgs = normalize_messages_for_harmony(r["prompt"])
            c_msgs = normalize_messages_for_harmony(r["chosen"])
            j_msgs = normalize_messages_for_harmony(r["rejected"])
            if not p_msgs or not c_msgs or not j_msgs:
                continue
            if c_msgs == j_msgs:
                continue

            # Ensure final assistant reply has non-empty content (Halo preference filter)
            if not c_msgs[-1].get("content") or not j_msgs[-1].get("content"):
                continue

            c_str = json.dumps(c_msgs, ensure_ascii=False)
            j_str = json.dumps(j_msgs, ensure_ascii=False)
            comp_budget = max(len(c_str), len(j_str))
            if comp_budget > int(max_chars_total * 0.55):
                continue

            touched = extract_touched_files(c_str) | extract_touched_files(j_str)
            sys_c = p_msgs[0]["content"]
            usr_c = p_msgs[1]["content"]
            prompt_budget = max(8000, max_chars_total - comp_budget - len(sys_c) - 1024)
            usr_c = budget_rtl_prompt(usr_c, touched, prompt_budget)
            p_final = [{"role": "system", "content": sys_c}, {"role": "user", "content": usr_c}]

            if estimate_tokens(json.dumps(p_final) + (c_str if len(c_str) >= len(j_str) else j_str)) > max_seq_tokens + 2000:
                continue

            rec = {
                "id": r["id"],
                "dpo_family": family,
                "pair_type": r.get("pair_type"),
                "pairing_scope": r.get("pairing_scope"),
                "reward_margin": r.get("reward_margin"),
                "prompt": p_final,
                "chosen": c_msgs,
                "rejected": j_msgs,
            }
            dpo_by_split[sp].append(rec)
            if family == "implementation_code":
                dpo_code_only_by_split[sp].append(rec)
            added += 1

            # Up-weight hard-negative sibling pairs in train split (2x)
            if upweight_hard_neg and sp == "train" and r.get("pair_type") == "accepted_vs_lost_sibling":
                dup = dict(rec)
                dup["id"] = rec["id"] + "::hard_neg_2x"
                dpo_by_split[sp].append(dup)
                if family == "implementation_code":
                    dpo_code_only_by_split[sp].append(dup)
        return added

    n_dpo_code_gold = _add_dpo_source("data/dpo/implementation_code_dpo.jsonl", "implementation_code", only_gold=True, upweight_hard_neg=True)
    n_dpo_hyp = _add_dpo_source("data/dpo/hypothesis_dpo.jsonl", "hypothesis", only_gold=False, upweight_hard_neg=False)
    n_dpo_scribe = _add_dpo_source("data/dpo/scribe_dpo.jsonl", "scribe", only_gold=False, upweight_hard_neg=False)
    print(f"  DPO rows assembled: code_gold={n_dpo_code_gold}, hyp={n_dpo_hyp}, scribe={n_dpo_scribe}")

    # =========================================================================
    # 3. HALO OFFLINE GRPO (`prompt`, `completions`, `rewards` — all 3 parallel slots together!)
    # =========================================================================
    ogrpo_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for grp in read_jsonl(hwe_rl_dir / "data/rlvr/grouped_rollouts.jsonl"):
        if grp["tier"] != "tier1_v2" or not grp.get("has_reward_variance"):
            continue
        if grp["group_scope"] != "within_round_parallel":
            continue
        sp = _SPLIT_TO_HF[grp["split"]]
        parent_rtl = snapshots.get(grp["parent_rtl_sha256"])
        if not parent_rtl:
            continue

        # Build completions where each candidate has either a verified RTL diff or hypothesis YAML
        cands = grp["candidates"]
        code_cands = [c for c in cands if c.get("rtl_diff")]
        use_code = len(code_cands) >= 2 and (max(c["reward"]["rlvr_reward"] for c in code_cands) - min(c["reward"]["rlvr_reward"] for c in code_cands) > 1e-4)
        active = code_cands if use_code else [c for c in cands if (c.get("hypothesis") or {}).get("hypothesis")]
        if len(active) < 2:
            continue

        completions: list[list[dict[str, Any]]] = []
        rewards: list[float] = []
        touched_all: set[str] = set()
        for c in active:
            hyp = c.get("hypothesis") or {}
            if use_code:
                body = (
                    f"### Plan: {hyp.get('title', '')} (`{hyp.get('category', 'micro_opt')}`)\n\n"
                    f"**Motivation:** {(hyp.get('motivation') or '').strip()}\n\n"
                    f"**Microarchitectural Change:** {(hyp.get('hypothesis') or '').strip()}\n\n"
                    f"### RTL Patch\n```diff\n{c['rtl_diff'].strip()}\n```"
                )
                touched_all |= extract_touched_files(c["rtl_diff"])
            else:
                body = json.dumps(hyp, indent=2, ensure_ascii=False)
            completions.append([{"role": "assistant", "content": body}])
            rewards.append(float(c["reward"]["rlvr_reward"]))

        if max(rewards) - min(rewards) < 1e-4:
            continue

        # Construct shared round prompt from parent RTL + metrics + lessons
        pm = grp.get("parent_metrics") or {}
        lessons_txt = "\n".join((grp.get("lessons_before") or [])[-40:]) or "(no lessons yet)"
        rtl_text = "\n\n".join(f"=== {k} ===\n{parent_rtl[k].rstrip()}" for k in sorted(parent_rtl))
        raw_user = (
            f"## Round {grp['round_id']} Hardware Optimization Task\n"
            f"Current fitness: {pm.get('fitness')} iter/s | Fmax: {pm.get('fmax_mhz')} MHz | LUT4: {pm.get('lut4')}\n"
            f"Critical path: {json.dumps(pm.get('critical_path'), ensure_ascii=False)}\n\n"
            f"## Distilled Lessons (LESSONS.md)\n{lessons_txt}\n\n"
            f"## Current SystemVerilog RTL\n{rtl_text}"
        )
        max_comp_chars = max(len(c[0]["content"]) for c in completions)
        user_budget = max(8000, max_chars_total - max_comp_chars - 2048)
        user_p = budget_rtl_prompt(raw_user, touched_all, user_budget)
        sys_p = (
            "You are an expert RISC-V CPU microarchitect optimizing an RV32IM core on Tang Nano 20K (GW2A-18C). "
            "Propose one high-impact improvement and output a clean unified diff on `rtl/*.sv`."
            if use_code
            else "You are an expert RISC-V CPU microarchitecture researcher. Propose one high-impact architectural hypothesis in JSON."
        )
        ogrpo_by_split[sp].append({
            "id": grp["group_id"],
            "mode": "rtl_code" if use_code else "hypothesis",
            "round_id": grp["round_id"],
            "prompt": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
            ],
            "completions": completions,
            "rewards": rewards,
        })

    # =========================================================================
    # 4. HALO ENVIRONMENTAL MULTI-TURN RL (`env_rl` — Optimize + Broken-Log Repair tasks!)
    # =========================================================================
    env_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # 4A. Optimize tasks from rlvr/tasks.jsonl (Tier 1 V2)
    for t in read_jsonl(hwe_rl_dir / "data/rlvr/tasks.jsonl"):
        if t["tier"] != "tier1_v2":
            continue
        sp = _SPLIT_TO_HF[t["split"]]
        rtl = snapshots.get(t["parent_rtl_sha256"])
        if not rtl:
            continue
        pm = t.get("parent_metrics") or {}
        lessons_txt = "\n".join((t.get("lessons_before") or [])[-30:]) or "(no lessons recorded yet)"
        user_msg = (
            f"## RTL Optimization Task (Round {t['round_id']})\n"
            f"Optimize this RV32IM CPU core in `cores/bench/rtl/*.sv` to maximize CoreMark iter/sec (Fmax × IPC) on Tang Nano 20K (GW2A-18C, 20,736 LUT4).\n\n"
            f"### Current Baseline Metrics\n"
            f"- Fitness: {pm.get('fitness')} iter/s\n"
            f"- Median Fmax: {pm.get('fmax_mhz')} MHz\n"
            f"- CoreMark Cycles: {pm.get('cycles')}\n"
            f"- LUT4: {pm.get('lut4')} | DFF: {pm.get('ff')} | Logic Levels: {pm.get('logic_levels')}\n"
            f"- Critical Path: {json.dumps(pm.get('critical_path'), ensure_ascii=False)}\n\n"
            f"### Distilled Lessons (LESSONS.md)\n{lessons_txt}\n\n"
            f"### Workspace Instructions\n"
            f"The current RTL files are mounted in your workspace under `cores/bench/rtl/`. "
            f"Use your file and bash tools to inspect the RTL, implement an architectural improvement, "
            f"verify with Verilator lint (`verilator --lint-only -Wall -Wno-MULTITOP -sv +incdir+cores/bench/rtl cores/bench/rtl/core_pkg.sv cores/bench/rtl/*.sv`), "
            f"run any available formal/cosim checks, fix any errors in the logs, and summarize your verified change when finished."
        )
        env_by_split[sp].append({
            "task_id": t["task_id"],
            "task_mode": "optimize",
            "round_id": t["round_id"],
            "parent_rtl_sha256": t["parent_rtl_sha256"],
            "parent_fitness": float(pm["fitness"]) if pm.get("fitness") else 12.12,
            "parent_fmax_mhz": float(pm["fmax_mhz"]) if pm.get("fmax_mhz") else 5.442,
            "parent_lut4": int(pm["lut4"]) if pm.get("lut4") else 12312,
            "rtl_files_json": json.dumps(rtl, ensure_ascii=False),
            "broken_error": "",
            "prompt": [{"role": "user", "content": user_msg}],
        })

    # 4B. Broken-Log Repair tasks from real broken/placement_failed V2 slots that have result RTL!
    n_repair = 0
    for s in slots_by_id.values():
        if s["tier"] != "tier1_v2":
            continue
        if s["outcome"] not in ("broken", "placement_failed"):
            continue
        if not s.get("result_rtl_sha256") or s["result_rtl_sha256"] not in snapshots:
            continue
        if not s.get("error"):
            continue
        sp = _SPLIT_TO_HF[s["split"]]
        broken_rtl = snapshots[s["result_rtl_sha256"]]
        hyp = s.get("hypothesis") or {}
        pm = s.get("parent_metrics") or {}
        user_msg = (
            f"## RTL Bug-Fix & Auto-Research Repair Task\n"
            f"An attempted optimization (`{hyp.get('title', 'RTL change')}`) broke hardware verification.\n\n"
            f"### Failure Log / Gate Verdict\n"
            f"- Failed Gate Class: `{s['reward']['outcome_fine']}`\n"
            f"- Error Details:\n```\n{s['error']}\n```\n\n"
            f"### Original Hypothesis Intent\n"
            f"{(hyp.get('hypothesis') or '').strip()}\n\n"
            f"### Implementing Agent Notes\n"
            f"{(s.get('implementation_notes') or '(none)').strip()[:1500]}\n\n"
            f"### Workspace Instructions\n"
            f"The broken RTL is mounted in `cores/bench/rtl/`. Inspect the failure log and RTL, "
            f"reproduce the failure using bash (`verilator --lint-only`, `formal/run_all.sh`, or `cosim`), "
            f"diagnose the root cause, fix the RTL so all verification gates pass while preserving the intended "
            f"optimization, and verify your fix before finishing."
        )
        env_by_split[sp].append({
            "task_id": f"repair::{s['slot_id']}",
            "task_mode": "repair",
            "round_id": s["round_id"],
            "parent_rtl_sha256": s["result_rtl_sha256"],
            "parent_fitness": float(pm["fitness"]) if pm.get("fitness") else 12.12,
            "parent_fmax_mhz": float(pm["fmax_mhz"]) if pm.get("fmax_mhz") else 5.442,
            "parent_lut4": int(pm["lut4"]) if pm.get("lut4") else 12312,
            "rtl_files_json": json.dumps(broken_rtl, ensure_ascii=False),
            "broken_error": s["error"],
            "prompt": [{"role": "user", "content": user_msg}],
        })
        n_repair += 1

    print(f"  Env-RL tasks assembled: optimize={sum(len(v) for v in env_by_split.values()) - n_repair}, repair={n_repair}")

    # Deterministically shuffle train splits only
    for bucket in (sft_by_split, dpo_by_split, dpo_code_only_by_split, ogrpo_by_split, env_by_split):
        rng.shuffle(bucket["train"])

    # Write all Halo-ready split directories
    summary: dict[str, Any] = {}
    for name, bucket in (
        ("sft", sft_by_split),
        ("dpo", dpo_by_split),
        ("dpo_code_gold", dpo_code_only_by_split),
        ("offline_grpo", ogrpo_by_split),
        ("env_rl", env_by_split),
    ):
        summary[name] = {}
        for sp in ("train", "validation", "test"):
            rows = bucket[sp]
            info = write_jsonl(out_dir / name / f"{sp}.jsonl", rows)
            summary[name][sp] = info
            print(f"  wrote {name}/{sp}.jsonl  rows={info['rows']:4d}  size={info['bytes']/(1024**2):6.2f} MB")

    (out_dir / "halo_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_halo] Done! Manifest written to {out_dir / 'halo_manifest.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Format HWE-RL into Halo-native datasets.")
    ap.add_argument("--hwe-rl-dir", type=Path, default=Path("../hwe-rl"))
    ap.add_argument("--out-dir", type=Path, default=Path("../hwe-rl/halo_formatted"))
    ap.add_argument("--max-seq-tokens", type=int, default=28000)
    args = ap.parse_args()
    build_halo_datasets(args.hwe_rl_dir.resolve(), args.out_dir.resolve(), max_seq_tokens=args.max_seq_tokens)


if __name__ == "__main__":
    main()
