#!/usr/bin/env python3
"""Generate on-policy Verilator-verified Offline GRPO groups with optional Verilator-feedback self-repair.

Samples K completions per task from a vLLM endpoint on `env_rl/{train,validation}.jsonl`
(never `test.jsonl`), grades each candidate diff deterministically with `git apply` +
exact-context applier + allowlist + Verilator `-Wall` (reusing `eval_hwe_rtl.py`), and writes
Halo Offline GRPO JSONL (`prompt`, `completions`, `rewards`).

When `--self-repair-attempts > 0` and a task has applying-but-lint-failing rollouts with zero
natural Verilator `-Wall` passes, the model is given the exact Verilator diagnostic for up to N
repair attempts. Any self-repaired diff that passes strict `git apply` + Verilator `-Wall` clean
receives a clean forward-looking single-shot `<think>` trace (zero meta-leakage) and is placed into
the original single-turn prompt's GRPO group as a `reward = 1.0` positive directly contrasted
against the model's own `0.20–0.35` lint-failing attempts.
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
from generate_hindsight_think_sft import (
    _TEACHER_SYSTEM_PROMPT,
    _build_compact_teacher_prompt,
    _clean_trace,
    _deterministic_fallback_trace,
    _extract_touched_files,
    _validate_trace,
)

_TMP_PATH_RE = re.compile(r"/[^\s:]+/(rtl/\S+)")


def _clean_verilator_diag(err_txt: str, max_chars: int = 1800) -> str:
    s = err_txt or ""
    if s.startswith("lint_failed:"):
        s = s[len("lint_failed:") :].strip()
    s = _TMP_PATH_RE.sub(r"\1", s)
    return s[:max_chars]


def _extract_verilator_codes(err_txt: str) -> list[str]:
    codes = sorted(set(re.findall(r"%(?:Warning|Error)-([A-Z0-9_]+)", err_txt or "")))
    return codes[:6]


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
    *,
    reward_mode: str = "v2",
) -> float:
    """Deterministic RLVR reward in [0.0, 1.0] for Verilator-verified RTL diffs.

    v2 fixes two Iter-1 flaws:
      1. `no_rtl_change` gets 0.0 (eliminates comment/no-op reward hacking).
      2. Steep gap between lint-fail (0.20..0.35) and Verilator `-Wall` clean pass (1.00) so
         `advantage_method: z_norm` puts strong negative advantage on lint-failing diffs whenever
         a Verilator-clean pass exists in the group.
    """
    if not ver["has_diff"] or not ver["allowlist_ok"]:
        return 0.0
    if not ver["diff_applies"]:
        frac = _hunk_match_fraction(rtl_files, diff_text) if (rtl_files and diff_text) else 0.0
        if reward_mode == "v1":
            return round(0.05 + 0.25 * frac, 4)
        return round(0.02 + 0.08 * frac, 4)
    if not ver["rtl_changed"]:
        return 0.25 if reward_mode == "v1" else 0.0
    if ver["lint_checked"]:
        if ver["lint_passed"]:
            return 1.0 if ver["strict_git_apply"] else 0.85
        err_txt = ver.get("error") or ""
        warnings_only = "%Warning" in err_txt and "%Error" not in err_txt
        if reward_mode == "v1":
            if warnings_only:
                return 0.55 if ver["strict_git_apply"] else 0.45
            return 0.40 if ver["strict_git_apply"] else 0.32
        n_warns = len(re.findall(r"%Warning", err_txt))
        if warnings_only:
            base = 0.22 if ver["strict_git_apply"] else 0.18
            return round(max(0.16, base - 0.015 * max(0, n_warns - 1)), 4)
        return 0.15 if ver["strict_git_apply"] else 0.12
    return 0.80 if ver["strict_git_apply"] else 0.65


def _generate_clean_singleshot_think(
    user_content: str,
    clean_diff: str,
    avoided_codes: list[str],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
    seed: int,
) -> str:
    """Produce a forward-looking single-shot `<think>` trace (no mention of prior attempt/errors)."""
    touched = _extract_touched_files(clean_diff)
    teacher_user = _build_compact_teacher_prompt(user_content, clean_diff, touched)
    if avoided_codes:
        teacher_user += (
            "\nIn your Verilator `-Wall` check, specifically double-check against "
            + ", ".join(avoided_codes)
            + " as a forward-looking precaution (never mention any prior failed attempt or error message)."
        )
    msgs = [
        {"role": "system", "content": _TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": teacher_user},
    ]
    for attempt, temp in enumerate((0.25, 0.5)):
        try:
            resp = call_openai_chat_full(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                seed=seed + attempt,
                temperature=temp,
                max_tokens=620,
                timeout=timeout,
                disable_thinking=True,
            )
            trace = _clean_trace(resp.get("content") or "")
            ok, _ = _validate_trace(trace, touched)
            if ok and "verilator reported" not in trace.lower() and "previous attempt" not in trace.lower():
                return trace
        except Exception:
            pass
    return _deterministic_fallback_trace(user_content, clean_diff, touched)


def _attempt_verilator_self_repair(
    msgs: list[dict[str, str]],
    rtl_files: dict[str, str],
    failed_content: str,
    verilator_error: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: float,
    seed: int,
    reasoning_effort: str | None = None,
    disable_thinking: bool = False,
) -> tuple[dict[str, str], dict[str, Any]] | None:
    """Run one Verilator-feedback self-repair turn; return clean single-shot assistant msg + verdict on strict pass."""
    clean_diag = _clean_verilator_diag(verilator_error)
    repair_user = (
        "Your unified diff applied cleanly, but `verilator --lint-only -Wall` failed with:\n"
        f"```\n{clean_diag}\n```\n"
        "Fix every Verilator error and warning above cleanly while preserving the intended RTL change and "
        "all top-level `core` I/O and RVFI contracts. Output ONLY a single complete unified diff against the "
        "ORIGINAL `rtl/*.sv` files inside a ```diff ... ``` block so strict `git apply` and `verilator --lint-only -Wall` both pass."
    )
    repair_msgs = list(msgs) + [
        {"role": "assistant", "content": failed_content},
        {"role": "user", "content": repair_user},
    ]
    try:
        resp = call_openai_chat_full(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=repair_msgs,
            seed=seed,
            temperature=0.45,
            max_tokens=max_tokens,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            disable_thinking=disable_thinking,
        )
    except Exception:
        return None

    content = resp.get("content") or ""
    diff_text = extract_unified_diff(content)
    if not diff_text:
        return None
    ver = verify_candidate_diff(rtl_files, diff_text, None, False, False)
    if not (ver["strict_git_apply"] and ver["rtl_changed"] and ver["lint_passed"]):
        return None

    # Clean content to concise single-shot diff block (no meta-apologies like "Here is the fixed diff:")
    clean_content = f"```diff\n{diff_text.rstrip()}\n```"
    asst_msg: dict[str, str] = {"role": "assistant", "content": clean_content}
    if not disable_thinking:
        user_content = msgs[-1].get("content") or ""
        codes = _extract_verilator_codes(verilator_error)
        asst_msg["reasoning_content"] = _generate_clean_singleshot_think(
            user_content,
            diff_text,
            codes,
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
            seed=seed + 1000,
        )
    return asst_msg, ver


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
    reward_mode: str = "v2",
    self_repair_attempts: int = 0,
) -> dict[str, Any] | None:
    msgs = build_eval_prompt(task)
    rtl_files = json.loads(task["rtl_files_json"])
    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []
    repair_candidates: list[tuple[float, str, str]] = []
    stats = {
        "strict": 0,
        "apply": 0,
        "lint": 0,
        "natural_lint": 0,
        "repaired_lint": 0,
        "repair_tried": 0,
        "trunc": 0,
        "api_err": 0,
        "think": 0,
        "think_chars": 0,
        "no_rtl_change": 0,
    }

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
        reward = score_verilator_rollout(ver, rtl_files=rtl_files, diff_text=diff_text, reward_mode=reward_mode)

        if resp["finish_reason"] == "length":
            stats["trunc"] += 1
        if ver["strict_git_apply"]:
            stats["strict"] += 1
        if ver["diff_applies"]:
            stats["apply"] += 1
            if not ver["rtl_changed"]:
                stats["no_rtl_change"] += 1
        if ver["lint_passed"]:
            stats["lint"] += 1
            stats["natural_lint"] += 1
        elif ver["diff_applies"] and ver["rtl_changed"] and ver.get("error"):
            repair_candidates.append((reward, content, ver["error"]))
        if reasoning.strip():
            stats["think"] += 1
            stats["think_chars"] += len(reasoning)

        asst_msg: dict[str, str] = {"role": "assistant", "content": content}
        if reasoning:
            asst_msg["reasoning_content"] = reasoning
        completions.append([asst_msg])
        rewards.append(reward)

    # Verilator-feedback self-repair: convert near-miss applying diffs into clean 1.0 positives
    if self_repair_attempts > 0 and stats["natural_lint"] == 0 and repair_candidates:
        # Try highest-reward (warning-only) candidates first
        repair_candidates.sort(key=lambda x: x[0], reverse=True)
        for idx, (_, fail_content, fail_err) in enumerate(repair_candidates[:self_repair_attempts]):
            stats["repair_tried"] += 1
            repaired = _attempt_verilator_self_repair(
                msgs,
                rtl_files,
                fail_content,
                fail_err,
                base_url=base_url,
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
                timeout=timeout,
                seed=base_seed + 500 + idx,
                reasoning_effort=reasoning_effort,
                disable_thinking=disable_thinking,
            )
            if repaired is not None:
                clean_msg, _ = repaired
                # Replace the lowest-reward failure so group size stays K while preserving the lint-fail hard negative
                if len(completions) >= num_samples:
                    worst_i = min(range(len(rewards)), key=lambda i: rewards[i])
                    completions[worst_i] = [clean_msg]
                    rewards[worst_i] = 1.0
                else:
                    completions.append([clean_msg])
                    rewards.append(1.0)
                stats["lint"] += 1
                stats["repaired_lint"] += 1
                break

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
        "has_lint_pass": max(rewards) >= 0.85,
        "has_apply": max(rewards) >= 0.15,
        "non_degenerate": len(set(rewards)) > 1,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate on-policy Verilator-graded Offline GRPO JSONL.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key-env", default="EVAL_API_KEY")
    ap.add_argument("--input-data", type=Path, required=True, help="env_rl/train.jsonl or validation.jsonl (never test).")
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--num-samples", type=int, default=6, help="Completions per prompt (K).")
    ap.add_argument("--base-seed", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-prompt-chars", type=int, default=155000, help="Skip prompts above ~40k tokens so nothing left-truncates.")
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = all tasks fitting max_prompt_chars.")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    ap.add_argument("--disable-thinking", action="store_true", help="Pass chat_template_kwargs={'enable_thinking': False}.")
    ap.add_argument("--reward-mode", choices=("v1", "v2"), default="v2")
    ap.add_argument("--self-repair-attempts", type=int, default=0, help="Verilator-feedback self-repair turns per near-miss task.")
    ap.add_argument(
        "--max-no-pass-ratio",
        type=float,
        default=0.0,
        help="If > 0, cap non-lint-pass groups in train.jsonl to at most ratio * lint_pass_groups (floor 160 total groups).",
    )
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
        f"K={args.num_samples} temp={args.temperature} max_tokens={args.max_tokens} "
        f"reward_mode={args.reward_mode} self_repair={args.self_repair_attempts}",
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
                base_seed=args.base_seed + idx * 13,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                reasoning_effort=args.reasoning_effort,
                disable_thinking=args.disable_thinking,
                reward_mode=args.reward_mode,
                self_repair_attempts=args.self_repair_attempts,
            )
            for idx, t in enumerate(tasks)
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done += 1
            if res is not None:
                results.append(res)
            if done % 25 == 0 or done == len(tasks):
                kept = sum(1 for r in results if args.keep_degenerate or r["non_degenerate"])
                all_r = [rw for r in results for rw in r["row"]["rewards"]]
                nat_l = sum(r["stats"]["natural_lint"] for r in results)
                rep_l = sum(r["stats"]["repaired_lint"] for r in results)
                rep_try = sum(r["stats"]["repair_tried"] for r in results)
                pass_grps = sum(1 for r in results if r["has_lint_pass"])
                stricts = sum(r["stats"]["strict"] for r in results)
                thinks = sum(r["stats"]["think"] for r in results)
                n_comp = max(1, len(all_r))
                print(
                    f"  progress {done}/{len(tasks)}: groups={len(results)} kept={kept} "
                    f"pass_grps={pass_grps} (nat={nat_l}, rep={rep_l}/{rep_try}) "
                    f"mean_r={statistics.fmean(all_r) if all_r else 0:.3f} "
                    f"strict={stricts/n_comp:.3f} think={thinks/n_comp:.2f}",
                    flush=True,
                )

    non_degen = [r for r in results if args.keep_degenerate or r["non_degenerate"]]
    non_degen.sort(key=lambda x: x["row"]["task_id"])

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    # Always write full unfiltered non-degenerate set as train_all.jsonl for records
    all_path = args.output_jsonl.with_name(args.output_jsonl.stem + "_all.jsonl")
    with all_path.open("w", encoding="utf-8") as fh:
        for r in non_degen:
            fh.write(json.dumps(r["row"], ensure_ascii=False) + "\n")

    # Optionally enrich train.jsonl so Verilator-clean pass groups dominate the GRPO gradient
    pass_groups = [r for r in non_degen if r["has_lint_pass"]]
    other_groups = [r for r in non_degen if not r["has_lint_pass"]]
    # Prefer apply-contrast groups among non-pass groups
    other_groups.sort(key=lambda r: (r["has_apply"], max(r["row"]["rewards"]) - min(r["row"]["rewards"])), reverse=True)

    if args.max_no_pass_ratio > 0 and pass_groups:
        target_other = max(int(len(pass_groups) * args.max_no_pass_ratio), max(0, 160 - len(pass_groups)))
        selected = pass_groups + other_groups[:target_other]
        selected.sort(key=lambda x: x["row"]["task_id"])
    else:
        selected = non_degen

    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r["row"], ensure_ascii=False) + "\n")

    all_rewards = [rw for r in results for rw in r["row"]["rewards"]]
    sel_rewards = [rw for r in selected for rw in r["row"]["rewards"]]
    summary = {
        "model": args.model,
        "input": str(args.input_data),
        "output": str(args.output_jsonl),
        "reward_mode": args.reward_mode,
        "self_repair_attempts": args.self_repair_attempts,
        "tasks_evaluated": len(tasks),
        "groups_total": len(results),
        "groups_non_degenerate": len(non_degen),
        "groups_with_lint_pass": len(pass_groups),
        "groups_written": len(selected),
        "pass_group_fraction_written": round(len(pass_groups) / max(1, len(selected)), 4),
        "total_completions_all": len(all_rewards),
        "total_completions_written": len(sel_rewards),
        "mean_reward_all": round(statistics.fmean(all_rewards), 4) if all_rewards else 0.0,
        "mean_reward_written": round(statistics.fmean(sel_rewards), 4) if sel_rewards else 0.0,
        "strict_git_apply_rate": round(sum(r["stats"]["strict"] for r in results) / max(1, len(all_rewards)), 4),
        "diff_apply_rate": round(sum(r["stats"]["apply"] for r in results) / max(1, len(all_rewards)), 4),
        "no_rtl_change_count": sum(r["stats"]["no_rtl_change"] for r in results),
        "natural_lint_passes": sum(r["stats"]["natural_lint"] for r in results),
        "repaired_lint_passes": sum(r["stats"]["repaired_lint"] for r in results),
        "repair_attempts_total": sum(r["stats"]["repair_tried"] for r in results),
        "lint_pass_rate_with_repair": round(sum(r["stats"]["lint"] for r in results) / max(1, len(all_rewards)), 4),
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
