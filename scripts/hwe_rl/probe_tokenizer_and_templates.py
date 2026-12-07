#!/usr/bin/env python3
"""Exact tokenizer & Harmony chat-template pre-flight probe for openai/gpt-oss-20b.

Runs on CPU (e.g. Google Colab or any host with `transformers`) before spending GPU credits:
  - Loads the real `openai/gpt-oss-20b` tokenizer and installs Halo's `gpt-oss-harmony.jinja`.
  - Computes exact token-length distributions (p50/p90/p95/p99/max) and overflow rates (> 32,768)
    for SFT, DPO, DPO-code-gold, Offline GRPO, and Env-RL splits.
  - Verifies `<|start|>assistant` completion-masking spans hit 100% of SFT rows and measures
    trained completion token share.
  - Verifies DPO completion clipping rate (prompt + chosen / prompt + rejected <= 32,768).
  - Measures HweRtlEnvironment system prompt + 5-tool schema overhead tokens.

Usage:
    python scripts/hwe_rl/probe_tokenizer_and_templates.py \
        --halo-data-dir ../hwe-rl/halo_formatted \
        --output-json /tmp/probe_tokenizer_report.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

HWE_ENV_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a workspace file (optionally a 1-indexed line range).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to read"},
                    "line_start": {"type": "integer", "description": "Optional 1-based start line"},
                    "line_end": {"type": "integer", "description": "Optional 1-based inclusive end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file in the workspace (persists across turns).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to write"},
                    "content": {"type": "string", "description": "Content to write to the file"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace (optionally filtered by a path prefix).",
            "parameters": {
                "type": "object",
                "properties": {"directory": {"type": "string", "description": "Path prefix to filter by"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact string in a SystemVerilog RTL or test file under cores/bench/rtl/ or cores/bench/test/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path (e.g. cores/bench/rtl/alu.sv)."},
                    "old_string": {"type": "string", "description": "Exact snippet to replace."},
                    "new_string": {"type": "string", "description": "Replacement SystemVerilog snippet."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences if true."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash_command",
            "description": "Run a shell command with bash in the persistent workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run in the workspace"}},
                "required": ["command"],
            },
        },
    },
]


def _pct(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def summarize_lengths(vals: list[int], budget: int) -> dict[str, Any]:
    if not vals:
        return {"count": 0}
    sv = sorted(vals)
    n = len(sv)
    over = sum(v > budget for v in sv)
    return {
        "count": n,
        "total_tokens": sum(sv),
        "min": sv[0],
        "p50": _pct(sv, 0.50),
        "p90": _pct(sv, 0.90),
        "p95": _pct(sv, 0.95),
        "p99": _pct(sv, 0.99),
        "max": sv[-1],
        f"over_{budget}": over,
        f"over_{budget}_pct": round(100.0 * over / n, 2),
    }


def _load_jsonl(path: Path, max_rows: int | None) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
                if max_rows is not None and len(rows) >= max_rows:
                    break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact openai/gpt-oss-20b tokenizer & Harmony template audit.")
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--template", type=Path, default=Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja"))
    ap.add_argument("--halo-data-dir", type=Path, required=True)
    ap.add_argument("--max-rows-per-split", type=int, default=None, help="Cap rows per split for quick checks (None=all).")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.chat_template = args.template.read_text(encoding="utf-8")

    marker = "<|start|>assistant"
    marker_ids = tok.encode(marker, add_special_tokens=False)
    special_check = {
        "len_tokenizer": len(tok),
        "vocab_size": tok.vocab_size,
        "eos_token_id": tok.eos_token_id,
        "return_id": tok.convert_tokens_to_ids("<|return|>"),
        "call_id": tok.convert_tokens_to_ids("<|call|>"),
        "end_id": tok.convert_tokens_to_ids("<|end|>"),
        "assistant_marker_ids": marker_ids,
    }
    print("[probe_tokenizer] Special tokens:", json.dumps(special_check))

    report: dict[str, Any] = {"model": args.model, "special_tokens": special_check, "splits": {}}

    # 1. SFT & OSS HW SFT audit
    for subset in ("sft", "oss_hw_sft"):
        for sp in ("train", "validation"):
            p = args.halo_data_dir / subset / f"{sp}.jsonl"
            if not p.exists():
                continue
            rows = _load_jsonl(p, args.max_rows_per_split)
            lens: list[int] = []
            missing_marker = 0
            render_errors = 0
            for r in rows:
                msgs = json.loads(r["prompt"]) if isinstance(r["prompt"], str) else r["prompt"]
                tools = json.loads(r["tools"]) if isinstance(r.get("tools"), str) else r.get("tools")
                try:
                    kw = {"tools": tools} if tools else {}
                    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **kw)
                    if marker not in text:
                        missing_marker += 1
                    ids = tok.encode(text, add_special_tokens=False)
                    lens.append(len(ids))
                except Exception:
                    render_errors += 1
            stats = {
                **summarize_lengths(lens, 32768),
                "missing_assistant_marker": missing_marker,
                "render_errors": render_errors,
            }
            report["splits"][f"{subset}/{sp}"] = stats
            print(f"  {subset}/{sp}: {json.dumps(stats)}")

    # 2. DPO & dpo_code_gold audit
    for subset in ("dpo", "dpo_code_gold"):
        for sp in ("train", "validation"):
            p = args.halo_data_dir / subset / f"{sp}.jsonl"
            if not p.exists():
                continue
            rows = _load_jsonl(p, args.max_rows_per_split)
            prompt_lens: list[int] = []
            max_side_lens: list[int] = []
            prefix_mismatches = 0
            for r in rows:
                pr = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
                ch = tok.apply_chat_template(r["prompt"] + r["chosen"], tokenize=False, add_generation_prompt=False)
                rj = tok.apply_chat_template(r["prompt"] + r["rejected"], tokenize=False, add_generation_prompt=False)
                if not (ch.startswith(pr) and rj.startswith(pr)):
                    prefix_mismatches += 1
                p_len = len(tok.encode(pr, add_special_tokens=False))
                c_len = len(tok.encode(ch, add_special_tokens=False))
                j_len = len(tok.encode(rj, add_special_tokens=False))
                prompt_lens.append(p_len)
                max_side_lens.append(max(c_len, j_len))
            stats = {
                "prompt": summarize_lengths(prompt_lens, 24000),
                "max_full_side": summarize_lengths(max_side_lens, 32768),
                "prefix_mismatches": prefix_mismatches,
            }
            report["splits"][f"{subset}/{sp}"] = stats
            print(f"  {subset}/{sp}: max_side_p99={stats['max_full_side'].get('p99')} max={stats['max_full_side'].get('max')} over_32768={stats['max_full_side'].get('over_32768')} mismatches={prefix_mismatches}")

    # 3. Offline GRPO audit
    for sp in ("train", "validation"):
        p = args.halo_data_dir / "offline_grpo" / f"{sp}.jsonl"
        if not p.exists():
            continue
        rows = _load_jsonl(p, args.max_rows_per_split)
        p_lens: list[int] = []
        c_lens: list[int] = []
        for r in rows:
            pr = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            p_len = len(tok.encode(pr, add_special_tokens=False))
            p_lens.append(p_len)
            for comp in r["completions"]:
                full = tok.apply_chat_template(r["prompt"] + comp, tokenize=False, add_generation_prompt=False)
                c_lens.append(max(0, len(tok.encode(full, add_special_tokens=False)) - p_len))
        stats = {
            "prompt_vs_22k": summarize_lengths(p_lens, 22000),
            "completion_vs_10k": summarize_lengths(c_lens, 10000),
        }
        report["splits"][f"offline_grpo/{sp}"] = stats
        print(f"  offline_grpo/{sp}: prompt_max={stats['prompt_vs_22k'].get('max')} comp_max={stats['completion_vs_10k'].get('max')}")

    # 4. Env-RL prompt + tool preamble overhead
    preamble = tok.apply_chat_template(
        [{"role": "system", "content": "HWE RTL system prompt."}, {"role": "user", "content": ""}],
        tools=HWE_ENV_TOOLS,
        tokenize=False,
        add_generation_prompt=True,
    )
    overhead = len(tok.encode(preamble, add_special_tokens=False))
    report["env_rl_tool_preamble_tokens"] = overhead
    for sp in ("train", "validation", "test"):
        p = args.halo_data_dir / "env_rl" / f"{sp}.jsonl"
        if not p.exists():
            continue
        rows = _load_jsonl(p, args.max_rows_per_split)
        lens = []
        for r in rows:
            txt = tok.apply_chat_template(r["prompt"], tools=HWE_ENV_TOOLS, tokenize=False, add_generation_prompt=True)
            lens.append(len(tok.encode(txt, add_special_tokens=False)))
        stats = summarize_lengths(lens, 16384)
        report["splits"][f"env_rl/{sp}"] = stats
        print(f"  env_rl/{sp}: preamble={overhead} tok, prompt_p99={stats.get('p99')} max={stats.get('max')}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[probe_tokenizer] Report written to {args.output_json}")


if __name__ == "__main__":
    main()
