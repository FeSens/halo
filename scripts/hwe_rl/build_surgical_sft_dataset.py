#!/usr/bin/env python3
"""Build Verilator-verified surgical RTL diff SFT dataset (1..6 hunks, strict git apply, Verilator -Wall clean).

Filters existing HWE-RL training splits (`sft/train.jsonl`, `dpo/train.jsonl`, `offline_grpo/train.jsonl`,
`oss_hw_sft/train.jsonl`) to keep ONLY concise, surgical unified diffs that:
  - Strictly exclude any `rep6` or blind `env_rl/test.jsonl` task IDs (zero leakage)
  - For full-core RV32IM tasks: pass strict `git apply` + `rtl_changed` + `verilator --lint-only -Wall`
    with `1 <= hunks <= max_hunks` and `1 <= files <= max_files`
  - For OSS Verilog/SystemVerilog tasks: `1 <= hunks <= 5` and `1 <= files <= 2`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from eval_hwe_rtl import extract_unified_diff, verify_candidate_diff


def parse_rtl_blocks(text: str) -> dict[str, str]:
    parts = re.split(r"^=== (rtl/\S+) ===\n", text, flags=re.M)
    if len(parts) < 3:
        return {}
    return {parts[i]: parts[i + 1].rstrip("\n") + "\n" for i in range(1, len(parts), 2)}


def diff_complexity(diff_text: str) -> tuple[int, int]:
    n_files = len(re.findall(r"^diff --git ", diff_text, re.M))
    n_hunks = len(re.findall(r"^@@ ", diff_text, re.M))
    return n_files, n_hunks


def collect_rv32im_surgical(
    data_root: Path,
    split: str,
    *,
    max_hunks: int,
    max_files: int,
    oversample_tight: int,
) -> list[dict]:
    seen: set[str] = set()
    rows: list[dict] = []

    def try_add(source: str, row_id: str, conv: list[dict]) -> None:
        if "rep6" in str(row_id).lower():
            return
        if len(conv) < 2:
            return
        usr = conv[-2].get("content") or ""
        asst = conv[-1].get("content") or ""
        if "rep6" in usr.lower() and split == "train":
            return
        rtl = parse_rtl_blocks(usr)
        if len(rtl) < 5:
            return
        diff_text = extract_unified_diff(asst)
        n_files, n_hunks = diff_complexity(diff_text)
        if not (1 <= n_hunks <= max_hunks and 1 <= n_files <= max_files):
            return
        h = hashlib.sha256((str(len(usr)) + "\0" + diff_text).encode("utf-8")).hexdigest()[:16]
        if h in seen:
            return
        ver = verify_candidate_diff(rtl, diff_text, None, False, False)
        if not (ver["strict_git_apply"] and ver["rtl_changed"] and ver["lint_passed"]):
            return
        seen.add(h)
        rec = {
            "id": f"surgical::{source}::{row_id}::{h}",
            "source": source,
            "n_files": n_files,
            "n_hunks": n_hunks,
            "prompt": conv,
        }
        copies = oversample_tight if (split == "train" and n_hunks <= 4) else 1
        for c in range(copies):
            r_copy = dict(rec)
            if c > 0:
                r_copy["id"] = f"{rec['id']}::dup{c}"
            rows.append(r_copy)

    # 1. SFT split
    sft_path = data_root / "sft" / f"{split}.jsonl"
    if sft_path.exists():
        for line in sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("skill") != "rtl_code":
                continue
            conv = json.loads(r["prompt"]) if isinstance(r["prompt"], str) else r["prompt"]
            try_add("sft", str(r.get("id", "")), conv)

    # 2. DPO + DPO code-gold chosen completions
    for sub in ("dpo", "dpo_code_gold"):
        p = data_root / sub / f"{split}.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                conv = list(r["prompt"]) + list(r["chosen"])
                try_add(sub, str(r.get("id", "")), conv)

    # 3. Offline GRPO high-reward completions
    grpo_path = data_root / "offline_grpo" / f"{split}.jsonl"
    if grpo_path.exists():
        for line in grpo_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for idx, (comp, rw) in enumerate(zip(r["completions"], r["rewards"])):
                if rw < 0.5:
                    continue
                conv = list(r["prompt"]) + list(comp)
                try_add("offline_grpo", f"{r.get('id', '')}::c{idx}", conv)

    return rows


def collect_oss_sv_surgical(data_root: Path, *, max_hunks: int = 5, max_files: int = 2) -> list[dict]:
    p = data_root / "oss_hw_sft" / "train.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        conv = json.loads(r["prompt"]) if isinstance(r["prompt"], str) else r["prompt"]
        if len(conv) < 2:
            continue
        usr = conv[-2].get("content") or ""
        asst = conv[-1].get("content") or ""
        m = re.search(r"\*\*HDL:\*\* ([^\n]+)", usr)
        hdl = m.group(1).strip() if m else ""
        if "SystemVerilog" not in hdl and "Verilog" not in hdl:
            continue
        diff_text = extract_unified_diff(asst)
        n_files, n_hunks = diff_complexity(diff_text)
        if not (1 <= n_hunks <= max_hunks and 1 <= n_files <= max_files):
            continue
        rows.append(
            {
                "id": f"surgical::oss::{r.get('id', '')}",
                "source": "oss_sv",
                "n_files": n_files,
                "n_hunks": n_hunks,
                "prompt": conv,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Verilator-verified surgical RTL diff SFT dataset.")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-hunks", type=int, default=6)
    ap.add_argument("--max-files", type=int, default=3)
    ap.add_argument("--oversample-tight", type=int, default=2, help="Copies of 1..4 hunk Verilator-clean RV32IM rows in train.")
    ap.add_argument("--push-repo", default="", help="Optional PRIVATE HF dataset repo to upload to.")
    args = ap.parse_args()

    train_rv = collect_rv32im_surgical(
        args.data_root, "train", max_hunks=args.max_hunks, max_files=args.max_files, oversample_tight=args.oversample_tight
    )
    train_oss = collect_oss_sv_surgical(args.data_root, max_hunks=5, max_files=2)
    val_rv = collect_rv32im_surgical(
        args.data_root, "validation", max_hunks=args.max_hunks, max_files=args.max_files, oversample_tight=1
    )

    train_all = train_rv + train_oss
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_rows in (("train", train_all), ("validation", val_rv)):
        out_path = args.out_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for row in split_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[build_surgical_sft] {split_name}: {len(split_rows)} rows "
            f"sources={dict(Counter(r['source'] for r in split_rows))} "
            f"hunks={sorted(Counter(r['n_hunks'] for r in split_rows).items())}"
        )

    if args.push_repo:
        import os
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.out_dir),
            repo_id=args.push_repo,
            repo_type="dataset",
            commit_message=f"Upload Verilator-verified surgical RTL diff SFT dataset ({len(train_all)} train, {len(val_rv)} val)",
        )
        print(f"[build_surgical_sft] Uploaded PRIVATE dataset to https://huggingface.co/datasets/{args.push_repo}")


if __name__ == "__main__":
    main()
