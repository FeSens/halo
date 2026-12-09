#!/usr/bin/env python3
"""General-capability regression check (GSM8K + MMLU STEM/CS) for Halo Competition post-training tracks.

Verifies that domain-specific RTL post-training preserves Nemotron-3.5-Lightning's general reasoning
and knowledge without catastrophic forgetting. Runs 100 deterministic GSM8K test problems + 100 MMLU
(computer_science + electrical_engineering) test items against any OpenAI-compatible vLLM endpoint.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from eval_hwe_rtl import call_openai_chat_full


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    """Load up to `limit` rows via `datasets` if installed, else HF Datasets Server REST API."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(dataset, config, split=f"{split}[:{limit}]")
        return [dict(row) for row in ds]
    except Exception:
        rows: list[dict[str, Any]] = []
        offset = 0
        while len(rows) < limit:
            length = min(100, limit - len(rows))
            qs = urllib.parse.urlencode(
                {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
            )
            url = f"https://datasets-server.huggingface.co/rows?{qs}"
            req = urllib.request.Request(url, headers={"User-Agent": "halo-hwe-rl-eval/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            batch = [r["row"] for r in data.get("rows", [])]
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)
        return rows[:limit]

_GSM_NUM_RE = re.compile(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)")
_LAST_NUM_RE = re.compile(r"[-+]?[0-9,]+(?:\.[0-9]+)?")
_MC_RE = re.compile(r"(?:answer(?:\s+is)?|option)\s*[:*\s]*\(?([A-D])\)?\b", re.I)


def _norm_num(s: str) -> str:
    s = s.replace(",", "").strip()
    try:
        v = float(s)
        return str(int(v)) if v.is_integer() else f"{v:.6g}"
    except ValueError:
        return s


def _extract_gsm8k_pred(text: str) -> str:
    m = _GSM_NUM_RE.search(text or "")
    if m:
        return _norm_num(m.group(1))
    m_box = re.findall(r"\\boxed\{([^}]+)\}", text or "")
    if m_box:
        nums = _LAST_NUM_RE.findall(m_box[-1])
        if nums:
            return _norm_num(nums[-1])
    nums = _LAST_NUM_RE.findall(text or "")
    return _norm_num(nums[-1]) if nums else ""


def _extract_mc_pred(text: str) -> str:
    s = (text or "").strip()
    m = _MC_RE.findall(s)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b([A-D])\b", s[-120:])
    return m2[-1].upper() if m2 else ""


def _eval_gsm8k_item(
    idx: int,
    q: str,
    gold: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
) -> dict[str, Any]:
    msgs = [
        {
            "role": "system",
            "content": "Solve the math problem step by step concisely and end your final line with `#### <number>`.",
        },
        {"role": "user", "content": q},
    ]
    try:
        resp = call_openai_chat_full(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=msgs,
            seed=42 + idx,
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=180.0,
        )
        pred = _extract_gsm8k_pred(resp["content"])
        ok = pred == gold
        return {"idx": idx, "gold": gold, "pred": pred, "correct": ok, "tokens": resp["completion_tokens"]}
    except Exception as exc:
        return {"idx": idx, "gold": gold, "pred": "", "correct": False, "error": str(exc), "tokens": 0}


def _eval_mmlu_item(
    idx: int,
    item: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
) -> dict[str, Any]:
    letters = ["A", "B", "C", "D"]
    gold = letters[int(item["answer"])]
    choices = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"]))
    msgs = [
        {
            "role": "system",
            "content": "Answer the multiple-choice question concisely and finish with `Answer: X` where X is A, B, C, or D.",
        },
        {"role": "user", "content": f"{item['question']}\n\n{choices}"},
    ]
    try:
        resp = call_openai_chat_full(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=msgs,
            seed=1000 + idx,
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=180.0,
        )
        pred = _extract_mc_pred(resp["content"])
        return {"idx": idx, "subject": item["subject"], "gold": gold, "pred": pred, "correct": pred == gold, "tokens": resp["completion_tokens"]}
    except Exception as exc:
        return {"idx": idx, "subject": item.get("subject", ""), "gold": gold, "pred": "", "correct": False, "error": str(exc), "tokens": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description="General-capability sanity check (GSM8K + MMLU STEM/CS).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key-env", default="EVAL_API_KEY")
    ap.add_argument("--n-gsm8k", type=int, default=100)
    ap.add_argument("--n-mmlu", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")

    gsm_ds = _fetch_hf_rows("openai/gsm8k", "main", "test", args.n_gsm8k)
    gsm_items = []
    for i, row in enumerate(gsm_ds):
        m = _GSM_NUM_RE.search(row["answer"])
        gold = _norm_num(m.group(1)) if m else ""
        gsm_items.append((i, row["question"], gold))

    mmlu_items = []
    per_subj = max(1, args.n_mmlu // 2)
    for subj in ("college_computer_science", "electrical_engineering"):
        ds_s = _fetch_hf_rows("cais/mmlu", subj, "test", per_subj)
        for row in ds_s:
            if len(mmlu_items) >= args.n_mmlu:
                break
            mmlu_items.append({"question": row["question"], "choices": row["choices"], "answer": row["answer"], "subject": subj})

    print(f"[eval_sanity] model={args.model} gsm8k={len(gsm_items)} mmlu={len(mmlu_items)}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        gsm_res = list(
            ex.map(
                lambda x: _eval_gsm8k_item(
                    x[0], x[1], x[2], base_url=args.base_url, api_key=api_key, model=args.model, max_tokens=args.max_tokens
                ),
                gsm_items,
            )
        )
        mmlu_res = list(
            ex.map(
                lambda x: _eval_mmlu_item(
                    x[0], x[1], base_url=args.base_url, api_key=api_key, model=args.model, max_tokens=args.max_tokens
                ),
                enumerate(mmlu_items),
            )
        )

    gsm_acc = round(sum(r["correct"] for r in gsm_res) / max(1, len(gsm_res)), 4)
    mmlu_acc = round(sum(r["correct"] for r in mmlu_res) / max(1, len(mmlu_res)), 4)
    out = {
        "model": args.model,
        "gsm8k_n": len(gsm_res),
        "gsm8k_acc": gsm_acc,
        "gsm8k_mean_tokens": round(sum(r["tokens"] for r in gsm_res) / max(1, len(gsm_res)), 1),
        "mmlu_n": len(mmlu_res),
        "mmlu_subjects": ["college_computer_science", "electrical_engineering"],
        "mmlu_acc": mmlu_acc,
        "mmlu_mean_tokens": round(sum(r["tokens"] for r in mmlu_res) / max(1, len(mmlu_res)), 1),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[eval_sanity] SUMMARY:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
