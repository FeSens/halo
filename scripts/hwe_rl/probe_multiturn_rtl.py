#!/usr/bin/env python3
"""Live multi-turn agentic tool-use & Verilator self-repair probe for openai/gpt-oss-20b.

Mirrors Halo's `HweRtlEnvironment` (`read_file`, `write_file`, `list_files`, `edit_file`,
`run_bash_command`) against a live OpenAI-compatible vLLM server (e.g. on Google Colab H100/A100)
so we can measure tool-call reliability, reasoning-token burn, turn counts, and Verilator self-repair
rates BEFORE launching paid multi-GPU Environmental GRPO.

Usage:
    python scripts/hwe_rl/probe_multiturn_rtl.py \
        --model openai/gpt-oss-20b \
        --base-url http://localhost:8000/v1 \
        --tasks-jsonl ../hwe-rl/halo_formatted/env_rl/validation.jsonl \
        --max-tasks 8 \
        --max-turns 8 \
        --reasoning-effort medium \
        --output-json /tmp/probe_multiturn_gptoss20b.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    from scripts.hwe_rl.eval_hwe_rtl import call_openai_chat_full
    from scripts.hwe_rl.probe_tokenizer_and_templates import HWE_ENV_TOOLS
except ImportError:
    from eval_hwe_rtl import call_openai_chat_full
    from probe_tokenizer_and_templates import HWE_ENV_TOOLS

SYSTEM_PROMPT = (
    "You are an expert RISC-V hardware design and verification agent optimizing an RV32IM CPU "
    "in SystemVerilog (`cores/bench/rtl/*.sv`) for CoreMark iter/sec (Fmax × IPC) on a Tang Nano 20K "
    "FPGA (Gowin GW2A-18C, 20,736 LUT4).\n\n"
    "You have ONLY these 5 tools: `list_files(directory)`, `read_file(path, line_start?, line_end?)`, "
    "`edit_file(path, old_string, new_string)`, `write_file(path, content)`, and `run_bash_command(command)`. "
    "There is no separate `search` tool; use `run_bash_command` (e.g. `grep -rn ...`) for searching.\n"
    "Rules:\n"
    "1. Modify ONLY files under `cores/bench/rtl/` or `cores/bench/test/`.\n"
    "2. Preserve the `core` top module I/O (`io_imem*`, `io_dmem*`, `io_rvfi_*_0`) and RV32IM semantics.\n"
    "3. Always self-check with `verilator --lint-only -Wall -Wno-MULTITOP -sv +incdir+cores/bench/rtl "
    "cores/bench/rtl/core_pkg.sv cores/bench/rtl/*.sv` after your last edit, inspect error logs carefully, "
    "and fix all issues before giving your final summary."
)

ALLOWED_PREFIXES = (
    "cores/bench/rtl/",
    "cores/bench/test/",
    "implementation_notes.md",
    "cores/bench/implementation_notes.md",
)


def _norm_path(path: str) -> str:
    clean = path.replace("\\", "/").lstrip("./")
    if clean.startswith("rtl/"):
        return f"cores/bench/{clean}"
    return clean


def _allowed(path: str) -> bool:
    norm = _norm_path(path)
    return ".." not in norm.split("/") and any(norm == p or norm.startswith(p) for p in ALLOWED_PREFIXES)


def _exec_tool(root: Path, name: str, raw_args: Any, bash_timeout: float) -> tuple[str, bool]:
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        if not isinstance(args, dict):
            return "error: tool arguments must be a JSON object", False
    except json.JSONDecodeError as exc:
        return f"error: malformed JSON arguments: {exc}", False

    if name == "list_files":
        prefix = _norm_path(str(args.get("directory") or ""))
        found = sorted(
            str(p.relative_to(root)).replace("\\", "/")
            for p in root.rglob("*")
            if p.is_file() and str(p.relative_to(root)).replace("\\", "/").startswith(prefix)
        )
        return ("\n".join(found) if found else "No files found"), True

    if name == "read_file":
        norm = _norm_path(str(args.get("path") or ""))
        fp = (root / norm).resolve()
        if not fp.is_relative_to(root.resolve()) or not fp.is_file():
            return f"Error: File not found: {norm}", False
        text = fp.read_text(encoding="utf-8", errors="replace")
        line_start = args.get("line_start")
        line_end = args.get("line_end")
        if line_start is not None or line_end is not None:
            all_lines = text.splitlines()
            s_idx = max(1, int(line_start or 1))
            e_idx = min(len(all_lines), int(line_end or len(all_lines)))
            sliced = [f"{i}: {all_lines[i - 1]}" for i in range(s_idx, e_idx + 1)]
            return ("\n".join(sliced) if sliced else "(empty line range)")[:16000], True
        return text[:16000], True

    if name == "write_file":
        norm = _norm_path(str(args.get("path") or ""))
        if not _allowed(norm):
            return f"error: writing outside allowed RTL/test paths is forbidden ({norm!r})", False
        fp = (root / norm).resolve()
        fp.parent.mkdir(parents=True, exist_ok=True)
        content = str(args.get("content") or "")
        fp.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} bytes to {norm}", True

    if name == "edit_file":
        norm = _norm_path(str(args.get("path") or ""))
        if not _allowed(norm):
            return f"error: writing outside allowed RTL/test paths is forbidden ({norm!r})", False
        fp = (root / norm).resolve()
        if not fp.is_file():
            return f"error: file not found: {norm}", False
        old_s = str(args.get("old_string") or "")
        new_s = str(args.get("new_string") or "")
        replace_all = bool(args.get("replace_all", False))
        cur = fp.read_text(encoding="utf-8", errors="replace")
        if old_s not in cur:
            return f"error: old_string not found in {norm}", False
        if not replace_all and cur.count(old_s) > 1:
            return f"error: old_string matches multiple locations in {norm}", False
        upd = cur.replace(old_s, new_s) if replace_all else cur.replace(old_s, new_s, 1)
        fp.write_text(upd, encoding="utf-8")
        return f"ok: edited {norm} ({len(upd)} chars)", True

    if name == "run_bash_command":
        cmd = str(args.get("command") or "")
        try:
            proc = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=bash_timeout,
            )
            out = proc.stdout or ""
            err = proc.stderr or ""
            combined = (out + ("\n[stderr]\n" + err if err else "")).strip()
            if proc.returncode != 0:
                return f"[exit {proc.returncode}]\n{combined[-12000:]}", True
            return (combined[:12000] or "(no output)"), True
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {bash_timeout}s", False

    return f"error: unknown tool {name!r}", False


def _grade_workspace(root: Path, initial: dict[str, str]) -> dict[str, Any]:
    rtl_changed = False
    allowlist_ok = True
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        rel = str(fp.relative_to(root)).replace("\\", "/")
        if rel.startswith("cores/bench/rtl/") and rel.endswith((".sv", ".v", ".svh", ".vh")):
            if fp.read_text(encoding="utf-8", errors="replace") != initial.get(rel):
                rtl_changed = True
        elif rel not in initial and not _allowed(rel):
            if not any(seg in rel.split("/") for seg in ("obj_dir", "sim_build", "__pycache__")):
                allowlist_ok = False

    verilator = shutil.which("verilator")
    lint_passed = False
    lint_err = ""
    if verilator and rtl_changed and allowlist_ok:
        rtl_dir = root / "cores/bench/rtl"
        svs = sorted(rtl_dir.glob("*.sv"))
        pkg = rtl_dir / "core_pkg.sv"
        if pkg in svs:
            svs = [pkg, *(p for p in svs if p != pkg)]
        proc = subprocess.run(
            [verilator, "--lint-only", "-Wall", "-Wno-MULTITOP", "-sv", f"+incdir+{rtl_dir}", *(str(p) for p in svs)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=60,
        )
        lint_passed = proc.returncode == 0
        if not lint_passed:
            lint_err = (proc.stderr or proc.stdout).strip()[:800]

    return {
        "allowlist_ok": allowlist_ok,
        "rtl_changed": rtl_changed,
        "lint_checked": bool(verilator),
        "lint_passed": lint_passed,
        "lint_err": lint_err,
    }


def run_episode(
    task: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    seed: int,
    timeout: float,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rtl_files: dict[str, str] = json.loads(task["rtl_files_json"])
    with tempfile.TemporaryDirectory(prefix="hwe_mt_probe_") as td:
        root = Path(td)
        initial: dict[str, str] = {}
        for rel, content in sorted(rtl_files.items()):
            norm = _norm_path(rel)
            fp = root / norm
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
            initial[norm] = content

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["prompt"][0]["content"]},
        ]

        tool_calls_total = 0
        tool_errors = 0
        verilator_self_checks = 0
        length_cuts = 0
        total_completion_tokens = 0
        completed = False
        turns_used = 0

        for turn in range(1, max_turns + 1):
            turns_used = turn
            resp = call_openai_chat_full(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                seed=seed + turn,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
                tools=HWE_ENV_TOOLS,
            )
            total_completion_tokens += resp["completion_tokens"]
            if resp["finish_reason"] == "length":
                length_cuts += 1

            tcalls = resp["tool_calls"]
            if not tcalls:
                messages.append({"role": "assistant", "content": resp["content"]})
                completed = bool(resp["content"].strip())
                break

            messages.append({"role": "assistant", "content": resp["content"], "tool_calls": tcalls})
            for tc in tcalls[:5]:
                tool_calls_total += 1
                fn = tc.get("function") or {}
                tname = fn.get("name") or ""
                targs = fn.get("arguments") or "{}"
                if tname == "run_bash_command" and "verilator" in str(targs):
                    verilator_self_checks += 1
                obs, ok = _exec_tool(root, tname, targs, bash_timeout=60.0)
                if not ok:
                    tool_errors += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{tool_calls_total}",
                    "name": tname,
                    "content": obs,
                })

        grade = _grade_workspace(root, initial)
        return {
            "task_id": task["task_id"],
            "task_mode": task.get("task_mode", "optimize"),
            "completed": completed,
            "turns_used": turns_used,
            "tool_calls": tool_calls_total,
            "tool_errors": tool_errors,
            "verilator_self_checks": verilator_self_checks,
            "length_cuts": length_cuts,
            "completion_tokens": total_completion_tokens,
            "elapsed_s": round(time.monotonic() - t0, 1),
            **grade,
            "transcript": messages,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Live multi-turn tool-use & Verilator probe for gpt-oss-20b.")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key-env", default="EVAL_API_KEY")
    ap.add_argument("--tasks-jsonl", type=Path, required=True)
    ap.add_argument("--max-tasks", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="medium")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    all_tasks = [json.loads(l) for l in args.tasks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    repairs = [t for t in all_tasks if t.get("task_mode") == "repair"]
    opts = [t for t in all_tasks if t.get("task_mode") != "repair"]
    selected = repairs[: args.max_tasks // 2] + opts[: max(0, args.max_tasks - len(repairs[: args.max_tasks // 2]))]

    results = []
    for i, task in enumerate(selected):
        print(f"[{i+1}/{len(selected)}] Running {task['task_id']} ({task.get('task_mode')})...")
        rec = run_episode(
            task,
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            seed=args.seed + i * 100,
            timeout=args.timeout,
        )
        short = {k: v for k, v in rec.items() if k != "transcript"}
        print("  ->", json.dumps(short))
        results.append(rec)

    n = max(1, len(results))
    summary = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "n_episodes": len(results),
        "completed_rate": round(sum(r["completed"] for r in results) / n, 3),
        "rtl_changed_rate": round(sum(r["rtl_changed"] for r in results) / n, 3),
        "lint_pass_rate": round(sum(r["lint_passed"] for r in results) / n, 3),
        "avg_turns": round(sum(r["turns_used"] for r in results) / n, 2),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in results) / n, 2),
        "tool_error_rate": round(sum(r["tool_errors"] for r in results) / max(1, sum(r["tool_calls"] for r in results)), 3),
        "avg_verilator_checks": round(sum(r["verilator_self_checks"] for r in results) / n, 2),
        "avg_completion_tokens": round(sum(r["completion_tokens"] for r in results) / n, 1),
    }
    print("\n[probe_multiturn_rtl] SUMMARY:", json.dumps(summary, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({"summary": summary, "episodes": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
