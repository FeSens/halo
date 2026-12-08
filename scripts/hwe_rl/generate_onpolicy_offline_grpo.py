#!/usr/bin/env python3
"""Generate on-policy Verilator-verified Offline GRPO groups from a served checkpoint.

Samples K completions per task from a vLLM endpoint on `env_rl/{train,validation}.jsonl`
(never `test.jsonl`), grades each candidate diff deterministically with `git apply` +
exact-context applier + allowlist + Verilator `-Wall` (reusing `eval_hwe_rtl.py`), and writes
Halo Offline GRPO JSONL (`prompt`, `completions`, `rewards`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

from eval_hwe_rtl import (
    build_eval_prompt,
    call_openai_chat_full,
    extract_unified_diff,
    verify_candidate_diff,
)


def _hunk_match_fraction(rtl_files: dict[str, str], diff_text: str) -> float:
    """Fraction of hunks in diff_text whose old context lines appear verbatim in their target rtl/*.sv file."""
    lines = diff_text.splitlines()
    cur_file: str | None = None
    hunks: list[tuple[str, list[str]]] = []
    cur_old: list[str] | None = None
    for ln in lines:
        if ln.startswith("diff --git "):
            if cur_file and cur_old is not None:
                hunks.append((cur_file, cur_old))
                cur_old = None
            m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
            cur_file = m.group(2) if m else None
        elif ln.startswith("@@"):
            if cur_file and cur_old is not None:
                hunks.append((cur_file, cur_old))
            cur_old = []
        elif cur_old is not None:
            if ln.startswith("-"):
                cur_old.append(ln[1:].rstrip())
            elif ln.startswith(" "):
                cur_old.append(ln[1:].rstrip())
            elif ln == "":
                cur_old.append("")
    if cur_file and cur_old is not None:
        hunks.append((cur_file, cur_old))
    if not hunks:
        return 0.0
    matched = 0
    for fn, old_blk in hunks:
        if not old_blk or fn not in rtl_files:
            continue
        flines = [s.rstrip() for s in rtl_files[fn].splitlines()]
        n = len(old_blk)
        if any(flines[i : i + n] == old_blk for i in range(len(flines) - n + 1)):
            matched += 1
    return matched / len(hunks)


def score_verilator_rollout(
    ver: dict[str, Any],
    rtl_files: dict[str, str] | None = None,
    diff_text: str = "",
) -> float:
    """Dense deterministic RLVR reward in [0.0, 1.0] for Verilator-verified RTL diffs."""
    if not ver["has_diff"] or not ver["allowlist_ok"]:
        return 0.0
    if not ver["diff_applies"]:
        frac = _hunk_match_fraction(rtl_files, diff_text) if (rtl_files and diff_text) else 0.0
        return round(0.05 + 0.25 * frac, 4)
    if not ver["rtl_changed"]:
        return 0.25
    if ver["lint_checked"]:
        if ver["lint_passed"]:
            return 1.0 if ver["strict_git_apply"] else 0.85
        err_txt = ver.get("error") or ""
        warnings_only = "%Warning" in err_txt and "%Error" not in err_txt
        if warnings_only:
            return 0.55 if ver["strict_git_apply"] else 0.45
        return 0.40 if ver["strict_git_apply"] else 0.32
    return 0.80 if ver["strict_git_apply"] else 0.65


def rollout_one_task(
    task: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    num_samples: int,
    base_seed: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
    reasoning_effort: str | None = None,
    disable_thinking: bool = False,
) -> dict[str, Any] | None:
    msgs = build_eval_prompt(task)
    rtl_files = json.loads(task["rtl_files_json"])
    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []
    stats = {"strict": 0, "apply": 0, "lint": 0, "trunc": 0, "api_err": 0, "think": 0, "think_chars": 0}

    for k in range(num_samples):
        try:
            resp = call_openai_chat_full(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                seed=base_seed + k,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
                disable_thinking=disable_thinking,
            )
        except Exception:
            stats["api_err"] += 1
            continue

        content = resp["content"] or ""
        reasoning = resp["reasoning"] or ""
        if not content.strip() and not reasoning.strip():
            continue

        diff_text = extract_unified_diff(content)
        ver = verify_candidate_diff(rtl_files, diff_text, None, False, False)
        reward = score_verilator_rollout(ver, rtl_files=rtl_files, diff_text=diff_text)

        if resp["finish_reason"] == "length":
            stats["trunc"] += 1
        if ver["strict_git_apply"]:
            stats["strict"] += 1
        if ver["diff_applies"]:
            stats["apply"] += 1
        if ver["lint_passed"]:
            stats["lint"] += 1
        if reasoning.strip():
            stats["think"] += 1
            stats["think_chars"] += len(reasoning)

        asst_msg: dict[str, str] = {"role": "assistant", "content": content}
        if reasoning:
            asst_msg["reasoning_content"] = reasoning
        completions.append([asst_msg])
        rewards.append(reward)

    if len(completions) < 2:
        return None

    return {
        "row": {
            "task_id": task["task_id"],
            "task_mode": task.get("task_mode", "optimize"),
            "prompt": msgs,
            "completions": completions,
            "rewards": rewards,
        },
        "stats": stats,
        "non_degenerate": len(set(rewards)) > 1,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate on-policy Verilator-graded Offline GRPO JSONL.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key-env", default="EVAL_API_KEY")
    ap.add_argument("--input-data", type=Path, required=True, help="env_rl/train.jsonl or validation.jsonl (never test).")
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--num-samples", type=int, default=4, help="Completions per prompt (K).")
    ap.add_argument("--base-seed", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--max-prompt-chars", type=int, default=155000, help="Skip prompts above ~40k tokens so nothing left-truncates.")
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = all tasks fitting max_prompt_chars.")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    ap.add_argument("--disable-thinking", action="store_true", help="Pass chat_template_kwargs={'enable_thinking': False}.")
    ap.add_argument("--keep-degenerate", action="store_true", help="Keep all-tied groups (default: drop them).")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    raw_tasks = [json.loads(line) for line in args.input_data.read_text(encoding="utf-8").splitlines() if line.strip()]

    tasks = []
    skipped_long = 0
    for t in raw_tasks:
        msgs = build_eval_prompt(t)
        if sum(len(m["content"]) for m in msgs) > args.max_prompt_chars:
            skipped_long += 1
            continue
        tasks.append(t)

    # Prioritize all repair tasks first, then optimize tasks
    repairs = [t for t in tasks if t.get("task_mode") == "repair"]
    opts = [t for t in tasks if t.get("task_mode") != "repair"]
    tasks = repairs + opts
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    print(
        f"[onpolicy_grpo] model={args.model} input={args.input_data.name} tasks={len(tasks)} "
        f"(repair={sum(t.get('task_mode')=='repair' for t in tasks)}, skipped_long={skipped_long}) "
        f"K={args.num_samples} temp={args.temperature} max_tokens={args.max_tokens}",
        flush=True,
    )

    results = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(
                rollout_one_task,
                t,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                num_samples=args.num_samples,
                base_seed=args.base_seed,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                reasoning_effort=args.reasoning_effort,
                disable_thinking=args.disable_thinking,
            )
            for t in tasks
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done += 1
            if res is not None:
                results.append(res)
            if done % 25 == 0 or done == len(tasks):
                kept = sum(1 for r in results if args.keep_degenerate or r["non_degenerate"])
                all_r = [rw for r in results for rw in r["row"]["rewards"]]
                lints = sum(r["stats"]["lint"] for r in results)
                stricts = sum(r["stats"]["strict"] for r in results)
                thinks = sum(r["stats"]["think"] for r in results)
                n_comp = max(1, len(all_r))
                print(
                    f"  progress {done}/{len(tasks)}: groups={len(results)} kept={kept} "
                    f"completions={len(all_r)} mean_r={statistics.fmean(all_r) if all_r else 0:.3f} "
                    f"strict={stricts/n_comp:.3f} lint_pass={lints/n_comp:.3f} think={thinks/n_comp:.2f}",
                    flush=True,
                )

    kept_rows = [r["row"] for r in results if args.keep_degenerate or r["non_degenerate"]]
    kept_rows.sort(key=lambda x: x["task_id"])

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_rewards = [rw for r in results for rw in r["row"]["rewards"]]
    summary = {
        "model": args.model,
        "input": str(args.input_data),
        "output": str(args.output_jsonl),
        "tasks_evaluated": len(tasks),
        "groups_total": len(results),
        "groups_non_degenerate": sum(1 for r in results if r["non_degenerate"]),
        "groups_written": len(kept_rows),
        "total_completions": len(all_rewards),
        "mean_reward": round(statistics.fmean(all_rewards), 4) if all_rewards else 0.0,
        "strict_git_apply_rate": round(sum(r["stats"]["strict"] for r in results) / max(1, len(all_rewards)), 4),
        "diff_apply_rate": round(sum(r["stats"]["apply"] for r in results) / max(1, len(all_rewards)), 4),
        "lint_pass_rate": round(sum(r["stats"]["lint"] for r in results) / max(1, len(all_rewards)), 4),
        "trunc_rate": round(sum(r["stats"]["trunc"] for r in results) / max(1, len(all_rewards)), 4),
        "think_rate": round(sum(r["stats"]["think"] for r in results) / max(1, len(all_rewards)), 4),
        "mean_think_chars": round(sum(r["stats"]["think_chars"] for r in results) / max(1, len(all_rewards)), 1),
        "api_errors": sum(r["stats"]["api_err"] for r in results),
    }
    summary_path = args.output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[onpolicy_grpo] SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
