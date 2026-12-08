#!/usr/bin/env python3
"""Generate grounded, Verilator-focused hindsight `<think>` traces for surgical RTL SFT rows.

Reads Verilator-verified surgical SFT splits (`train.jsonl`, `validation.jsonl` from
`scarionn/hwe-rl-halo-surgical-sft`) and queries a served base model (e.g., Base
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` via vLLM) to produce concise,
forward-looking engineering reasoning traces stored in each assistant message's
`reasoning_content` field while keeping the verified unified diff in `content` untouched.

Every trace is programmatically checked for:
  - Zero hindsight/meta leakage ("provided diff", "reference patch", etc.)
  - Concise length (60..600 words so inference never hits truncation cliffs)
  - Grounding in the actual modified `rtl/*.sv` file(s)
  - No stray `<think>` tags or raw diff blocks inside `reasoning_content`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

from eval_hwe_rtl import call_openai_chat_full, extract_unified_diff

_LEAKAGE_PATTERNS = (
    "provided diff",
    "given diff",
    "reference diff",
    "ground truth",
    "ground-truth",
    "reference patch",
    "target diff",
    "target patch",
    "the diff above",
    "the patch above",
    "shown diff",
    "supplied diff",
    "as shown in the diff",
    "looking at the diff",
    "from the diff",
    "hindsight",
)

_TEACHER_SYSTEM_PROMPT = (
    "You are an expert RISC-V RTL designer and Verilator verification engineer writing your internal "
    "step-by-step engineering thought process BEFORE writing a unified diff patch.\n"
    "Rules (strictly enforced):\n"
    "1. Write ONLY plain-text first-person reasoning (200 to 420 words). No markdown headings, no bullet spam, "
    "no `<think>` or `</think>` tags, and do NOT paste unified diffs or ```diff code blocks.\n"
    "2. Write strictly forward-looking reasoning as if you are solving the task from scratch. NEVER mention "
    "any provided/given/reference/ground-truth diff or patch.\n"
    "3. Explicitly cover four concrete steps:\n"
    "   - Root cause or optimization bottleneck identified from the task description and RTL.\n"
    "   - Exact file name(s) (e.g. `rtl/alu.sv`) and specific surrounding signals/blocks to edit.\n"
    "   - The minimal surgical change (few hunks) preserving top-level `core` I/O and RVFI contracts.\n"
    "   - A brief Verilator `-Wall` check: signal bit-widths (`WIDTHEXPAND`/`WIDTHTRUNC`), module port wiring "
    "(`PINMISSING`), `always_comb` declaration/evaluation order (`ALWCOMBORDER`), no duplicate/unused signals, "
    "and exact verbatim context lines so `git apply` succeeds cleanly."
)


def _extract_touched_files(diff_text: str) -> list[str]:
    files = re.findall(r"^diff --git a/(\S+) b/(\S+)", diff_text, re.M)
    out: list[str] = []
    seen: set[str] = set()
    for a_p, b_p in files:
        p = b_p or a_p
        if p not in seen:
            seen.add(p)
            out.append(p)
    if not out:
        for p in re.findall(r"^\+\+\+ b/(\S+)", diff_text, re.M):
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def _extract_hunk_context_snippets(file_text: str, diff_text: str, target_path: str, max_chars: int = 12000) -> str:
    """Keep top declarations + local windows around changed lines if a file is long."""
    if len(file_text) <= max_chars:
        return file_text
    lines = file_text.splitlines()
    keep_idx: set[int] = set(range(min(100, len(lines))))

    # Find @@ -start,count headers for this file
    in_file = False
    for ln in diff_text.splitlines():
        if ln.startswith("diff --git "):
            in_file = f"b/{target_path}" in ln or f"a/{target_path}" in ln
        elif in_file and ln.startswith("@@"):
            m = re.match(r"^@@ -(\d+)(?:,(\d+))?", ln)
            if m:
                start = max(0, int(m.group(1)) - 1)
                cnt = int(m.group(2)) if m.group(2) else 1
                lo = max(0, start - 30)
                hi = min(len(lines), start + cnt + 30)
                keep_idx.update(range(lo, hi))

    out: list[str] = []
    prev = -2
    for idx in sorted(keep_idx):
        if idx > prev + 1 and out:
            out.append("... [omitted unchanged lines] ...")
        out.append(f"{idx + 1}: {lines[idx]}")
        prev = idx
    res = "\n".join(out)
    return res[:max_chars]


def _build_compact_teacher_prompt(user_content: str, diff_text: str, touched_files: list[str]) -> str:
    """Distill a 30k-token full-core RTL prompt down to task header + touched files + verified change."""
    parts = re.split(r"^=== (rtl/\S+) ===\n", user_content, flags=re.M)
    if len(parts) >= 3:
        header = parts[0].strip()
        if len(header) > 6000:
            header = header[:4500] + "\n... [truncated] ...\n" + header[-1200:]
        rtl_blocks = {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}
        file_sections: list[str] = []
        selected = list(touched_files)
        if "rtl/core.sv" in rtl_blocks and "rtl/core.sv" not in selected and len(rtl_blocks["rtl/core.sv"]) <= 10000:
            selected.append("rtl/core.sv")
        for fp in selected:
            body = rtl_blocks.get(fp)
            if body is None:
                continue
            snippet = _extract_hunk_context_snippets(body, diff_text, fp, max_chars=12000)
            file_sections.append(f"=== {fp} ===\n{snippet}")
        task_ctx = header + "\n\n" + "\n\n".join(file_sections)
    else:
        task_ctx = user_content
        if len(task_ctx) > 16000:
            task_ctx = task_ctx[:12000] + "\n... [truncated] ...\n" + task_ctx[-3500:]

    trimmed_diff = diff_text[:10000]
    return (
        "Below is an RTL engineering task and the exact verified solution change that passes strict `git apply` "
        "and Verilator `-Wall`. Write the concise internal engineering thought process (200-420 words, plain text, "
        "strictly forward-looking, never mentioning any given/reference diff) that leads directly to this exact change.\n\n"
        f"<TASK_CONTEXT>\n{task_ctx}\n</TASK_CONTEXT>\n\n"
        f"<VERIFIED_SOLUTION_CHANGE>\n{trimmed_diff}\n</VERIFIED_SOLUTION_CHANGE>\n\n"
        "Output ONLY the concise internal engineering thought process:"
    )


def _clean_trace(text: str) -> str:
    # Strip any stray think tags or fenced diff blocks
    s = re.sub(r"</?think>", "", text or "", flags=re.I)
    s = re.sub(r"```diff[\s\S]*?```", "", s, flags=re.I)
    s = re.sub(r"```[\s\S]*?```", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _validate_trace(trace: str, touched_files: list[str]) -> tuple[bool, str]:
    if not trace:
        return False, "empty"
    low = trace.lower()
    for pat in _LEAKAGE_PATTERNS:
        if pat in low:
            return False, f"leak:{pat}"
    if "diff --git " in trace or "@@ -" in trace:
        return False, "contains_raw_diff"
    words = trace.split()
    if len(words) < 55:
        return False, f"too_short:{len(words)}"
    if len(words) > 620:
        return False, f"too_long:{len(words)}"
    rtl_targets = [f for f in touched_files if f.startswith("rtl/")]
    if rtl_targets:
        basenames = [Path(f).name.lower() for f in rtl_targets]
        if not any((f.lower() in low or bn in low) for f, bn in zip(rtl_targets, basenames)):
            return False, "missing_target_file"
    return True, "ok"


def _deterministic_fallback_trace(user_content: str, diff_text: str, touched_files: list[str]) -> str:
    """Grounded fallback plan extracted strictly from task header, touched files, and hunk headers."""
    first_lines = [ln.strip() for ln in user_content.splitlines() if ln.strip()][:3]
    goal = " ".join(first_lines)[:260]
    hunks = re.findall(r"^@@ [^\n]+ @@([^\n]*)", diff_text, re.M)
    n_hunks = max(1, len(hunks))
    files_str = ", ".join(touched_files) if touched_files else "the target RTL module"
    added_sigs = sorted(
        set(re.findall(r"^\+\s*(?:logic|wire|reg|localparam)\b[^;=\n]{0,60}", diff_text, re.M))
    )[:4]
    sig_note = (
        f" New or updated declarations ({'; '.join(s.lstrip('+').strip() for s in added_sigs)}) "
        "must match exact operand bit-widths."
        if added_sigs
        else " All modified expressions must preserve exact operand bit-widths without implicit truncation or expansion."
    )
    return (
        f"Let me analyze the hardware task carefully: {goal}\n"
        f"The minimal surgical change is localized to {files_str} across {n_hunks} focused hunk(s), "
        "leaving the rest of the RTL untouched so we keep top-level module interfaces and RVFI contracts intact."
        f"{sig_note} Before emitting the unified diff, I should double-check Verilator -Wall hygiene: "
        "no WIDTHEXPAND or WIDTHTRUNC mismatches, no PINMISSING or unconnected ports across module instances, "
        "signals declared before use inside always_comb blocks to avoid ALWCOMBORDER, and no duplicate or unused "
        "declarations. Finally, I will copy the exact verbatim context lines from the source file into each hunk "
        "so strict git apply succeeds cleanly."
    )


def _generate_one(
    key: str,
    user_content: str,
    asst_content: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    base_seed: int,
) -> dict[str, Any]:
    diff_text = extract_unified_diff(asst_content) or asst_content
    touched = _extract_touched_files(diff_text)
    teacher_user = _build_compact_teacher_prompt(user_content, diff_text, touched)
    msgs = [
        {"role": "system", "content": _TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": teacher_user},
    ]

    last_reason = "unattempted"
    for attempt, temp in enumerate((0.25, 0.45, 0.65)):
        try:
            resp = call_openai_chat_full(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                seed=base_seed + attempt,
                temperature=temp,
                max_tokens=720,
                timeout=timeout,
                disable_thinking=True,
            )
            trace = _clean_trace(resp.get("content") or "")
            ok, reason = _validate_trace(trace, touched)
            if ok:
                return {"key": key, "trace": trace, "used_fallback": False, "attempts": attempt + 1, "reason": "ok"}
            last_reason = reason
        except Exception as exc:
            last_reason = f"exc:{type(exc).__name__}"

    return {
        "key": key,
        "trace": _deterministic_fallback_trace(user_content, diff_text, touched),
        "used_fallback": True,
        "attempts": 3,
        "reason": last_reason,
    }


def _row_dedup_key(row: dict[str, Any]) -> str:
    conv = row["prompt"]
    usr = conv[-2].get("content") or ""
    asst = conv[-1].get("content") or ""
    return hashlib.sha256((usr + "\0" + asst).encode("utf-8")).hexdigest()[:24]


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate grounded hindsight <think> traces for surgical RTL SFT.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key-env", default="EVAL_API_KEY")
    ap.add_argument("--input-train", type=Path, required=True)
    ap.add_argument("--input-val", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--base-seed", type=int, default=777)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    train_rows = [json.loads(ln) for ln in args.input_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in args.input_val.read_text(encoding="utf-8").splitlines() if ln.strip()]

    unique_jobs: dict[str, tuple[str, str]] = {}
    for row in train_rows + val_rows:
        k = _row_dedup_key(row)
        if k not in unique_jobs:
            conv = row["prompt"]
            unique_jobs[k] = (conv[-2].get("content") or "", conv[-1].get("content") or "")

    print(
        f"[hindsight_think] model={args.model} train={len(train_rows)} val={len(val_rows)} "
        f"unique={len(unique_jobs)} concurrency={args.concurrency}",
        flush=True,
    )

    trace_map: dict[str, dict[str, Any]] = {}
    done = 0
    items = list(unique_jobs.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(
                _generate_one,
                k,
                usr,
                asst,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                timeout=args.timeout,
                base_seed=args.base_seed + idx * 7,
            )
            for idx, (k, (usr, asst)) in enumerate(items)
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            trace_map[res["key"]] = res
            done += 1
            if done % 50 == 0 or done == len(items):
                ok_n = sum(1 for v in trace_map.values() if not v["used_fallback"])
                words = [len(v["trace"].split()) for v in trace_map.values()]
                print(
                    f"  progress {done}/{len(items)}: llm_ok={ok_n}/{done} ({100*ok_n/done:.1f}%) "
                    f"mean_words={statistics.fmean(words):.0f}",
                    flush=True,
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    def _write_split(rows: list[dict[str, Any]], out_path: Path) -> None:
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                k = _row_dedup_key(row)
                trace = trace_map[k]["trace"]
                new_row = dict(row)
                new_conv = [dict(m) for m in row["prompt"]]
                new_conv[-1]["reasoning_content"] = trace
                new_row["prompt"] = new_conv
                fh.write(json.dumps(new_row, ensure_ascii=False) + "\n")

    _write_split(train_rows, args.output_dir / "train.jsonl")
    _write_split(val_rows, args.output_dir / "validation.jsonl")

    all_words = sorted(len(v["trace"].split()) for v in trace_map.values())
    n_ok = sum(1 for v in trace_map.values() if not v["used_fallback"])
    n_fb = sum(1 for v in trace_map.values() if v["used_fallback"])
    summary = {
        "model": args.model,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "unique_rows": len(unique_jobs),
        "llm_verified_rows": n_ok,
        "llm_verified_rate": round(n_ok / max(1, len(unique_jobs)), 4),
        "fallback_rows": n_fb,
        "mean_think_words": round(statistics.fmean(all_words), 1) if all_words else 0.0,
        "p50_think_words": all_words[len(all_words) // 2] if all_words else 0,
        "p95_think_words": all_words[int(len(all_words) * 0.95)] if all_words else 0,
        "max_think_words": all_words[-1] if all_words else 0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[hindsight_think] SUMMARY:", json.dumps(summary, indent=2), flush=True)

    # Print 2 sample traces for visual audit
    for i, row in enumerate((val_rows[:1] + train_rows[:1])):
        k = _row_dedup_key(row)
        print(f"\n--- SAMPLE TRACE {i} ({row.get('source')}, fallback={trace_map[k]['used_fallback']}) ---")
        print(trace_map[k]["trace"][:1200], flush=True)


if __name__ == "__main__":
    main()
