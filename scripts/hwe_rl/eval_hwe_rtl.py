#!/usr/bin/env python3
"""Reproducible hardware-verified evaluation harness for HWE-RL (ft-gpt-oss).

Evaluates a base or fine-tuned model across >= 3 seeds on held-out Rep 6 RV32IM tasks
(`optimize` + `repair`) via an OpenAI-compatible inference server (vLLM, Nebius Token Factory,
or local vLLM) and grades every generated RTL diff with deterministic EDA verification tools:
  - Unified diff extraction + clean `git apply` against the held-out parent RTL snapshot
  - Sandbox allowlist check (only `rtl/*.sv` touched)
  - Non-trivial RTL change check
  - Verilator `-Wall` lint (when `verilator` is installed)
  - Optional `riscv-formal` BMC + CoreMark/random cosim + FPGA timing (when `--harness-root` is given)

Example:
    python scripts/hwe_rl/eval_hwe_rtl.py \
        --model openai/gpt-oss-20b \
        --base-url http://localhost:8000/v1 \
        --eval-data /path/to/env_rl/test.jsonl \
        --seeds 42,43,44 \
        --max-tasks 40 \
        --output-json /tmp/eval_base.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

_DIFF_FENCE_RE = re.compile(r"```diff\s*\n([\s\S]*?)```", re.I)
_DIFF_GIT_RE = re.compile(r"(diff --git a/\S+ b/\S+[\s\S]*)")

EVAL_SYSTEM_PROMPT = (
    "You are an expert RISC-V hardware designer and verification engineer. "
    "Output a concise engineering analysis followed by a single clean unified diff inside a ```diff ... ``` block "
    "modifying ONLY files under `rtl/*.sv` (e.g. `diff --git a/rtl/alu.sv b/rtl/alu.sv`). "
    "Preserve the `core` top module I/O and RVFI retirement contracts, and ensure Verilator -Wall cleanliness."
)


def extract_unified_diff(text: str) -> str:
    """Extract and normalize a unified diff touching `rtl/*.sv` from model output."""
    m = _DIFF_FENCE_RE.search(text or "")
    raw = m.group(1) if m else ""
    if not raw:
        m2 = _DIFF_GIT_RE.search(text or "")
        raw = m2.group(1) if m2 else ""
    if not raw.strip():
        return ""
    # Normalize cores/bench/rtl/ -> rtl/ so git apply resolves cleanly against normalized snapshots
    lines = []
    for line in raw.splitlines(keepends=True):
        if line.startswith(("diff --git ", "--- a/", "+++ b/")):
            line = line.replace("a/cores/bench/rtl/", "a/rtl/").replace("b/cores/bench/rtl/", "b/rtl/")
        lines.append(line)
    out = "".join(lines)
    return out if out.endswith("\n") else out + "\n"


def check_diff_allowlist(diff_text: str) -> bool:
    """Return True iff every file header in the diff stays strictly inside rtl/."""
    headers = re.findall(r"^diff --git a/(\S+) b/(\S+)", diff_text, re.M)
    paths: list[str] = [p for pair in headers for p in pair]
    if not paths:
        paths = re.findall(r"^(?:---|\+\+\+) [ab]/(\S+)", diff_text, re.M)
    if not paths:
        return False
    for p in paths:
        if not p.startswith("rtl/"):
            return False
        if ".." in p.split("/"):
            return False
    return True


def call_openai_chat_full(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
    reasoning_effort: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'EMPTY'}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def call_openai_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
    reasoning_effort: str | None = None,
) -> str:
    return call_openai_chat_full(
        base_url=base_url,
        api_key=api_key,
        model=model,
        messages=messages,
        seed=seed,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
    )["content"]


def _apply_context_hunks(td_path: Path, diff_text: str) -> tuple[bool, str]:
    """Deterministic exact-context applier for bare-`@@` / Codex-style unified diffs.

    Only applies when every hunk matches a unique contiguous block in the target file under `rtl/`.
    """
    lines = diff_text.splitlines()
    sections: list[tuple[str, list[list[str]]]] = []
    cur_file: str | None = None
    cur_hunks: list[list[str]] = []
    cur_hunk: list[str] | None = None

    for ln in lines:
        if ln.startswith("diff --git "):
            if cur_file and cur_hunk is not None:
                cur_hunks.append(cur_hunk)
                cur_hunk = None
            if cur_file and cur_hunks:
                sections.append((cur_file, cur_hunks))
            m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
            cur_file = m.group(2) if m else None
            cur_hunks = []
        elif ln.startswith("+++ "):
            path_part = ln[4:].strip().split("\t", 1)[0]
            if path_part.startswith("b/"):
                path_part = path_part[2:]
            if path_part.startswith("cores/bench/rtl/"):
                path_part = path_part.replace("cores/bench/rtl/", "rtl/", 1)
            if cur_file is None or path_part != "/dev/null":
                cur_file = path_part
        elif ln.startswith(("--- ", "index ", "new file mode", "deleted file mode")):
            continue
        elif ln.startswith("@@"):
            if cur_hunk is not None:
                cur_hunks.append(cur_hunk)
            cur_hunk = []
        elif cur_hunk is not None:
            if ln.startswith("\\ No newline"):
                continue
            cur_hunk.append(ln)

    if cur_file and cur_hunk is not None:
        cur_hunks.append(cur_hunk)
    if cur_file and cur_hunks:
        sections.append((cur_file, cur_hunks))

    if not sections:
        return False, "no_parseable_hunks"

    staged: dict[Path, list[str]] = {}
    for rel, hunks in sections:
        if not rel.startswith("rtl/") or ".." in rel.split("/"):
            return False, f"disallowed_path:{rel}"
        fp = (td_path / rel).resolve()
        if not fp.is_relative_to(td_path.resolve()):
            return False, f"path_escape:{rel}"
        file_lines = staged.get(fp)
        if file_lines is None:
            file_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines() if fp.exists() else []
        for h_idx, h in enumerate(hunks):
            old_blk: list[str] = []
            new_blk: list[str] = []
            for ln in h:
                if ln.startswith("+"):
                    new_blk.append(ln[1:])
                elif ln.startswith("-"):
                    old_blk.append(ln[1:])
                elif ln.startswith(" "):
                    old_blk.append(ln[1:])
                    new_blk.append(ln[1:])
                elif ln == "":
                    old_blk.append("")
                    new_blk.append("")
                else:
                    return False, f"malformed_hunk_line:{rel}:{h_idx}"
            if not old_blk:
                if not file_lines:
                    file_lines = list(new_blk)
                    continue
                return False, f"empty_context:{rel}:{h_idx}"
            n = len(old_blk)
            matches = [i for i in range(len(file_lines) - n + 1) if file_lines[i : i + n] == old_blk]
            if not matches:
                old_norm = [s.rstrip() for s in old_blk]
                matches = [
                    i
                    for i in range(len(file_lines) - n + 1)
                    if [s.rstrip() for s in file_lines[i : i + n]] == old_norm
                ]
            if len(matches) != 1:
                return False, f"hunk_match_count={len(matches)}:{rel}:{h_idx}"
            pos = matches[0]
            file_lines = file_lines[:pos] + new_blk + file_lines[pos + n :]
        staged[fp] = file_lines

    for fp, flines in staged.items():
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("\n".join(flines) + "\n", encoding="utf-8")
    return True, "ok"


def verify_candidate_diff(
    rtl_files: dict[str, str],
    diff_text: str,
    harness_root: Path | None,
    run_formal: bool,
    run_cosim: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "has_diff": bool(diff_text.strip()),
        "allowlist_ok": False,
        "strict_git_apply": False,
        "diff_applies": False,
        "rtl_changed": False,
        "lint_checked": False,
        "lint_passed": False,
        "formal_checked": False,
        "formal_passed": False,
        "cosim_checked": False,
        "cosim_passed": False,
        "error": None,
    }
    if not result["has_diff"]:
        result["error"] = "no_diff"
        return result
    if not check_diff_allowlist(diff_text):
        result["error"] = "sandbox_violation"
        return result
    result["allowlist_ok"] = True

    with tempfile.TemporaryDirectory(prefix="hwe_eval_") as td:
        td_path = Path(td)
        for rel, content in rtl_files.items():
            fp = td_path / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        patch_path = td_path / "candidate.diff"
        patch_path.write_text(diff_text, encoding="utf-8")

        ap = subprocess.run(
            ["git", "apply", "--recount", "--whitespace=nowarn", str(patch_path)],
            cwd=td,
            capture_output=True,
            text=True,
        )
        if ap.returncode == 0:
            result["strict_git_apply"] = True
            result["diff_applies"] = True
        else:
            ok_ctx, ctx_reason = _apply_context_hunks(td_path, diff_text)
            if not ok_ctx:
                result["error"] = f"git_apply_failed: {ap.stderr.strip()[:160]} | ctx={ctx_reason}"
                return result
            result["diff_applies"] = True

        # Verify at least one .sv file changed
        changed = False
        rtl_dir = td_path / "rtl"
        for fp in sorted(rtl_dir.rglob("*.sv")):
            rel = str(fp.relative_to(td_path)).replace("\\", "/")
            if fp.read_text(encoding="utf-8", errors="replace") != rtl_files.get(rel):
                changed = True
                break
        if not changed:
            result["error"] = "no_rtl_change"
            return result
        result["rtl_changed"] = True

        verilator_bin = shutil.which("verilator")
        if verilator_bin:
            result["lint_checked"] = True
            sv_files = sorted(rtl_dir.glob("*.sv"))
            pkg = rtl_dir / "core_pkg.sv"
            if pkg in sv_files:
                sv_files = [pkg, *(p for p in sv_files if p != pkg)]
            lint = subprocess.run(
                [
                    verilator_bin,
                    "--lint-only",
                    "-Wall",
                    "-Wno-MULTITOP",
                    "-sv",
                    f"+incdir+{rtl_dir}",
                    *(str(p) for p in sv_files),
                ],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if lint.returncode != 0:
                result["error"] = f"lint_failed: {(lint.stderr or lint.stdout).strip()[:300]}"
                return result
            result["lint_passed"] = True

        if harness_root and run_formal and (harness_root / "formal/run_all.sh").exists():
            result["formal_checked"] = True
            env = {**os.environ, "RTL_DIR": str(rtl_dir)}
            fres = subprocess.run(
                ["bash", str(harness_root / "formal/run_all.sh")],
                cwd=str(harness_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if fres.returncode != 0:
                result["error"] = "formal_failed"
                return result
            result["formal_passed"] = True

        if harness_root and run_cosim and (harness_root / "test/cosim/run_cosim.py").exists():
            result["cosim_checked"] = True
            cres = subprocess.run(
                ["python3", str(harness_root / "test/cosim/run_cosim.py"), "--rtl-dir", str(rtl_dir)],
                cwd=str(harness_root),
                capture_output=True,
                text=True,
                timeout=180,
            )
            if cres.returncode != 0:
                result["error"] = "cosim_failed"
                return result
            result["cosim_passed"] = True

    return result


def build_eval_prompt(task: dict[str, Any]) -> list[dict[str, str]]:
    rtl_files = json.loads(task["rtl_files_json"])
    rtl_dump = "\n\n".join(f"=== {k} ===\n{rtl_files[k].rstrip()}" for k in sorted(rtl_files))
    base_user = task["prompt"][0]["content"] if task.get("prompt") else ""
    full_user = (
        f"{base_user}\n\n"
        f"## Current SystemVerilog RTL\n{rtl_dump}\n\n"
        f"Respond with a concise plan and ONE complete unified diff in a ```diff``` code block modifying only `rtl/*.sv`."
    )
    return [
        {"role": "system", "content": EVAL_SYSTEM_PROMPT},
        {"role": "user", "content": full_user},
    ]


def eval_one_task(
    task: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
    harness_root: Path | None,
    run_formal: bool,
    run_cosim: bool,
    reasoning_effort: str | None = None,
    disable_thinking: bool = False,
    save_reply: bool = False,
) -> dict[str, Any]:
    msgs = build_eval_prompt(task)
    try:
        resp = call_openai_chat_full(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=msgs,
            seed=seed,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            disable_thinking=disable_thinking,
        )
    except Exception as exc:
        return {
            "task_id": task["task_id"],
            "task_mode": task.get("task_mode", "optimize"),
            "seed": seed,
            "error": f"api_error: {type(exc).__name__}: {exc}",
            "finish_reason": "error",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_chars": 0,
            "content_chars": 0,
            "diff_applies": False,
            "strict_git_apply": False,
            "lint_passed": False,
            "formal_passed": False,
            "cosim_passed": False,
            "score": 0.0,
        }

    reply = resp["content"]
    diff_text = extract_unified_diff(reply)
    rtl_files = json.loads(task["rtl_files_json"])
    ver = verify_candidate_diff(rtl_files, diff_text, harness_root, run_formal, run_cosim)
    if not ver["has_diff"] and resp["finish_reason"] == "length":
        ver["error"] = "length_truncated_before_diff"

    # Composite verification score in [0, 1]
    score = 0.0
    if ver["diff_applies"] and ver["rtl_changed"]:
        score = 0.25
        if ver["lint_checked"]:
            score = 0.60 if ver["lint_passed"] else 0.10
        if ver["formal_checked"]:
            score = 0.85 if ver["formal_passed"] else min(score, 0.35)
        if ver["cosim_checked"]:
            score = 1.00 if ver["cosim_passed"] else min(score, 0.55)

    out = {
        "task_id": task["task_id"],
        "task_mode": task.get("task_mode", "optimize"),
        "seed": seed,
        "finish_reason": resp["finish_reason"],
        "prompt_tokens": resp["prompt_tokens"],
        "completion_tokens": resp["completion_tokens"],
        "reasoning_chars": len(resp["reasoning"]),
        "content_chars": len(reply),
        **ver,
        "score": score,
    }
    if save_reply:
        out["reply_preview"] = reply[:8000]
        out["diff_preview"] = diff_text[:8000]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate base vs fine-tuned model on HWE-RL held-out RTL tasks.")
    ap.add_argument("--model", required=True, help="Model name served by the endpoint.")
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--api-key-env", default="EVAL_API_KEY", help="Env var holding API key (e.g. NEBIUS_API_KEY).")
    ap.add_argument("--eval-data", type=Path, required=True, help="Path to env_rl/test.jsonl (or validation.jsonl).")
    ap.add_argument("--seeds", default="42,43,44", help="Comma-separated evaluation seeds (>= 3 for Halo submission).")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    ap.add_argument("--disable-thinking", action="store_true", help="Pass chat_template_kwargs={'enable_thinking': False} (Nemotron/Qwen non-thinking mode).")
    ap.add_argument("--max-tasks", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--harness-root", type=Path, default=None)
    ap.add_argument("--run-formal", action="store_true")
    ap.add_argument("--run-cosim", action="store_true")
    ap.add_argument("--save-samples", type=int, default=0, help="Include raw reply/diff previews for first N tasks of seed 0.")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    tasks = [json.loads(line) for line in args.eval_data.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Include all repair tasks + deterministic slice of optimize tasks up to max_tasks
    repairs = [t for t in tasks if t.get("task_mode") == "repair"]
    opts = [t for t in tasks if t.get("task_mode") != "repair"]
    selected = repairs[: args.max_tasks // 2] + opts[: max(0, args.max_tasks - len(repairs[: args.max_tasks // 2]))]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    print(
        f"[eval_hwe_rtl] model={args.model} tasks={len(selected)} "
        f"(repair={sum(t.get('task_mode')=='repair' for t in selected)}) seeds={seeds} "
        f"reasoning_effort={args.reasoning_effort} disable_thinking={args.disable_thinking}"
    )

    per_seed_summaries = []
    all_records = []
    for seed_idx, seed in enumerate(seeds):
        recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [
                ex.submit(
                    eval_one_task,
                    t,
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    seed=seed,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    harness_root=args.harness_root,
                    run_formal=args.run_formal,
                    run_cosim=args.run_cosim,
                    reasoning_effort=args.reasoning_effort,
                    disable_thinking=args.disable_thinking,
                    save_reply=(seed_idx == 0 and t_idx < args.save_samples),
                )
                for t_idx, t in enumerate(selected)
            ]
            for fut in concurrent.futures.as_completed(futs):
                recs.append(fut.result())

        n = max(1, len(recs))
        err_counts: dict[str, int] = {}
        for r in recs:
            err = r.get("error")
            if err:
                bucket = err.split(":", 1)[0]
                err_counts[bucket] = err_counts.get(bucket, 0) + 1
        s_summary = {
            "seed": seed,
            "n_tasks": len(recs),
            "strict_git_apply_rate": round(sum(r.get("strict_git_apply", False) for r in recs) / n, 4),
            "diff_apply_rate": round(sum(r["diff_applies"] for r in recs) / n, 4),
            "lint_pass_rate": round(sum(r["lint_passed"] for r in recs) / n, 4),
            "formal_pass_rate": round(sum(r["formal_passed"] for r in recs) / n, 4),
            "cosim_pass_rate": round(sum(r["cosim_passed"] for r in recs) / n, 4),
            "length_trunc_rate": round(sum(r.get("finish_reason") == "length" for r in recs) / n, 4),
            "mean_completion_tokens": round(statistics.fmean(r.get("completion_tokens", 0) for r in recs), 1),
            "mean_score": round(statistics.fmean(r["score"] for r in recs), 4),
            "error_buckets": err_counts,
        }
        per_seed_summaries.append(s_summary)
        all_records.extend(recs)
        print(f"  seed={seed}: {json.dumps(s_summary)}")

    by_mode: dict[str, dict[str, Any]] = {}
    for mode in ("repair", "optimize"):
        sub = [r for r in all_records if r.get("task_mode") == mode]
        if sub:
            by_mode[mode] = {
                "n_evals": len(sub),
                "diff_apply_rate": round(sum(r["diff_applies"] for r in sub) / len(sub), 4),
                "lint_pass_rate": round(sum(r["lint_passed"] for r in sub) / len(sub), 4),
                "mean_score": round(statistics.fmean(r["score"] for r in sub), 4),
            }

    agg = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "disable_thinking": args.disable_thinking,
        "n_tasks": len(selected),
        "repeats": len(seeds),
        "mean_strict_git_apply_rate": round(statistics.fmean(x["strict_git_apply_rate"] for x in per_seed_summaries), 4),
        "mean_diff_apply_rate": round(statistics.fmean(x["diff_apply_rate"] for x in per_seed_summaries), 4),
        "mean_lint_pass_rate": round(statistics.fmean(x["lint_pass_rate"] for x in per_seed_summaries), 4),
        "mean_length_trunc_rate": round(statistics.fmean(x["length_trunc_rate"] for x in per_seed_summaries), 4),
        "mean_score": round(statistics.fmean(x["mean_score"] for x in per_seed_summaries), 4),
        "by_mode": by_mode,
        "per_seed": per_seed_summaries,
        "records": all_records,
    }
    print("\n[eval_hwe_rtl] AGGREGATE:", json.dumps({k: v for k, v in agg.items() if k != "records"}, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
