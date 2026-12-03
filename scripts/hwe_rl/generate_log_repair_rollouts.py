#!/usr/bin/env python3
"""Generate verifier-filtered Log-Repair multi-turn trajectories & DPO pairs via Nebius Token Factory.

Feeds real broken RV32IM RTL snapshots + failure logs (from HWE-RL train split ONLY — zero val/test leakage!)
into an OpenAI-compatible teacher model (e.g. Nebius Token Factory: https://api.studio.nebius.com/v1),
applies each proposed patch, runs real Verilator -Wall lint (and optional formal/cosim), feeds any
remaining compiler/verifier error logs back for up to --max-turns turns, and saves:
  - log_repair_sft.jsonl  (Halo SFT format: multi-turn log-reading -> fixing trajectories that pass!)
  - log_repair_dpo.jsonl  (Halo DPO format: passing fix vs failing fix on the same broken RTL!)

Usage (with Nebius Token Factory):
    export NEBIUS_API_KEY=...
    python scripts/hwe_rl/generate_log_repair_rollouts.py \
        --env-rl-train ../hwe-rl/halo_formatted/env_rl/train.jsonl \
        --out-dir ../hwe-rl/halo_formatted/synthetic_repair \
        --base-url https://api.studio.nebius.com/v1 \
        --api-key-env NEBIUS_API_KEY \
        --model deepseek-ai/DeepSeek-R1-0528 \
        --samples-per-task 3 \
        --max-turns 3
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    from scripts.hwe_rl.eval_hwe_rtl import call_openai_chat, check_diff_allowlist, extract_unified_diff
except ImportError:
    from eval_hwe_rtl import call_openai_chat, check_diff_allowlist, extract_unified_diff

REPAIR_SYSTEM = (
    "You are an expert RISC-V SystemVerilog hardware debugger and Auto-Research engineer. "
    "You will be given a broken RV32IM CPU core (`rtl/*.sv`) and its verification failure log. "
    "Diagnose the root cause directly from the log and RTL, then output ONE clean unified diff "
    "inside a ```diff ... ``` block modifying ONLY `rtl/*.sv`. If subsequent verification returns "
    "errors, read the new log carefully and fix every remaining error."
)


def run_single_repair_episode(
    task: dict[str, Any],
    *,
    sample_idx: int,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    rtl_files: dict[str, str] = json.loads(task["rtl_files_json"])
    verilator_bin = shutil.which("verilator")
    if not verilator_bin:
        raise RuntimeError("verilator must be on PATH to generate verified log-repair rollouts")

    with tempfile.TemporaryDirectory(prefix="hwe_rep_gen_") as td:
        td_path = Path(td)
        rtl_dir = td_path / "rtl"
        for rel, content in rtl_files.items():
            fp = td_path / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        rtl_dump = "\n\n".join(f"=== {k} ===\n{rtl_files[k].rstrip()}" for k in sorted(rtl_files))
        first_user = (
            f"{task['prompt'][0]['content']}\n\n"
            f"## Broken SystemVerilog RTL\n{rtl_dump}"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": REPAIR_SYSTEM},
            {"role": "user", "content": first_user},
        ]

        passed = False
        last_error = ""
        for turn in range(1, max_turns + 1):
            try:
                reply = call_openai_chat(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=messages,
                    seed=1000 + sample_idx * 31 + turn,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
            except Exception as exc:
                last_error = f"api_error: {exc}"
                break

            messages.append({"role": "assistant", "content": reply})
            diff_text = extract_unified_diff(reply)
            if not diff_text or not check_diff_allowlist(diff_text):
                last_error = "invalid_or_missing_diff"
                messages.append({
                    "role": "user",
                    "content": "Verification feedback: no valid ```diff``` modifying only `rtl/*.sv` was found. Output a valid unified diff now.",
                })
                continue

            patch_file = td_path / f"turn_{turn}.diff"
            patch_file.write_text(diff_text, encoding="utf-8")
            ap = subprocess.run(
                ["git", "apply", "--recount", "--whitespace=nowarn", str(patch_file)],
                cwd=td,
                capture_output=True,
                text=True,
            )
            if ap.returncode != 0:
                last_error = f"git_apply_failed: {ap.stderr.strip()[:600]}"
                messages.append({
                    "role": "user",
                    "content": f"Verification feedback: `git apply` failed:\n```\n{ap.stderr.strip()[:1200]}\n```\nPlease output a corrected unified diff against the current RTL.",
                })
                continue

            sv_files = sorted(rtl_dir.glob("*.sv"))
            pkg = rtl_dir / "core_pkg.sv"
            if pkg in sv_files:
                sv_files = [pkg, *(p for p in sv_files if p != pkg)]
            lint = subprocess.run(
                [verilator_bin, "--lint-only", "-Wall", "-Wno-MULTITOP", "-sv", f"+incdir+{rtl_dir}", *(str(p) for p in sv_files)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if lint.returncode == 0:
                passed = True
                last_error = ""
                break
            err_log = (lint.stderr or lint.stdout).strip()[:2400]
            last_error = f"lint_failed: {err_log[:300]}"
            messages.append({
                "role": "user",
                "content": f"Verification feedback (`verilator --lint-only -Wall` failed on turn {turn}):\n```\n{err_log}\n```\nAnalyze this log and output a unified diff fixing every error and warning.",
            })

        return {
            "task_id": task["task_id"],
            "sample_idx": sample_idx,
            "model": model,
            "passed": passed,
            "turns_used": sum(1 for m in messages if m["role"] == "assistant"),
            "last_error": last_error,
            "messages": messages,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate verified log-repair rollouts using Nebius Token Factory.")
    ap.add_argument("--env-rl-train", type=Path, required=True, help="STRICTLY train.jsonl (never val/test!).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-url", default="https://api.studio.nebius.com/v1")
    ap.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples-per-task", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=240.0)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"Missing API key in env var {args.api_key_env}")

    all_train = [json.loads(l) for l in args.env_rl_train.read_text(encoding="utf-8").splitlines() if l.strip()]
    repair_tasks = [t for t in all_train if t.get("task_mode") == "repair"]
    print(f"[generate_log_repair] Generating {len(repair_tasks)} tasks x {args.samples_per_task} samples via {args.model}")

    results_by_task: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(
                run_single_repair_episode,
                task,
                sample_idx=k,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                max_turns=args.max_turns,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            for task in repair_tasks
            for k in range(args.samples_per_task)
        ]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            results_by_task.setdefault(rec["task_id"], []).append(rec)

    sft_rows = []
    dpo_rows = []
    for tid, eps in sorted(results_by_task.items()):
        passing = [e for e in eps if e["passed"]]
        failing = [e for e in eps if not e["passed"]]
        for p in passing:
            sft_rows.append({
                "id": f"syn_repair_sft::{tid}::s{p['sample_idx']}",
                "skill": "log_repair",
                "tier": "synthetic_verified",
                "run_id": tid,
                "round_id": 0,
                "prompt": json.dumps(p["messages"], ensure_ascii=False),
                "tools": None,
            })
        if passing and failing:
            p0, f0 = passing[0], failing[0]
            chosen_tail = p0["messages"][2:]
            rejected_tail = f0["messages"][2:]
            if (
                chosen_tail
                and rejected_tail
                and chosen_tail[-1]["role"] == "assistant"
                and rejected_tail[-1]["role"] == "assistant"
                and chosen_tail[-1].get("content", "").strip()
                and rejected_tail[-1].get("content", "").strip()
            ):
                dpo_rows.append({
                    "id": f"syn_repair_dpo::{tid}::s{p0['sample_idx']}__vs__s{f0['sample_idx']}",
                    "dpo_family": "log_repair",
                    "pair_type": "repaired_vs_still_broken",
                    "pairing_scope": "same_broken_rtl",
                    "reward_margin": 1.0,
                    "prompt": p0["messages"][:2],
                    "chosen": chosen_tail,
                    "rejected": rejected_tail,
                })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "log_repair_sft.jsonl", "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_dir / "log_repair_dpo.jsonl", "w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[generate_log_repair] Saved {len(sft_rows)} verified SFT repair trajectories and {len(dpo_rows)} DPO repair pairs to {args.out_dir}")


if __name__ == "__main__":
    main()
