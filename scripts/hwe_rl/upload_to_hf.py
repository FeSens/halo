#!/usr/bin/env python3
"""Upload Halo-formatted HWE-RL dataset splits to private HuggingFace Hub dataset repos.

Creates private repos by default (required while working during the Halo Competition;
flip to public only before final submission).

Split hygiene:
  - Training repos (`hwe-rl-halo-sft`, `hwe-rl-halo-oss-hw-sft`, `hwe-rl-halo-dpo`,
    `hwe-rl-halo-dpo-code-gold`, `hwe-rl-halo-offline-grpo`, `hwe-rl-halo-env-rl`) receive
    ONLY `train.jsonl` and `validation.jsonl` so Halo trainers evaluate strictly on
    `validation` (Halo prefers a `test` split over `validation` when both exist).
  - All held-out `test.jsonl` splits are uploaded to a separate blind-evaluation repo
    (`<namespace>/hwe-rl-halo-eval`) used exclusively for final scoring.

Usage:
    python scripts/hwe_rl/upload_to_hf.py --namespace scarionn \
        --halo-data-dir ../hwe-rl/halo_formatted
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

SUBSETS = [
    ("sft", "hwe-rl-halo-sft", "Multi-skill SFT (RTL diffs, hypotheses, Scribe lessons, agent trajectories)"),
    ("oss_hw_sft", "hwe-rl-halo-oss-hw-sft", "Open-source hardware repo commit SFT across 30 iconic RTL repos (VexRiscv, LiteX, Ibex, CVA6, Rocket-Chip, BOOM, etc.)"),
    ("dpo", "hwe-rl-halo-dpo", "3-slot parallel hardware preference pairs (RTL code gold + hypotheses + scribe)"),
    ("dpo_code_gold", "hwe-rl-halo-dpo-code-gold", "Pure Tier-1 V2 verified RTL unified-diff preference pairs"),
    ("offline_grpo", "hwe-rl-halo-offline-grpo", "3-slot parallel round rollout groups with continuous hardware RLVR rewards"),
    ("env_rl", "hwe-rl-halo-env-rl", "Multi-turn Environmental GRPO tasks (RTL optimization + broken-log repair)"),
]


def build_card(repo_id: str, subset: str, desc: str, splits_note: str) -> str:
    return (
        "---\n"
        "license: apache-2.0\n"
        "tags:\n"
        "  - halo-competition\n"
        "  - hardware-design\n"
        "  - risc-v\n"
        "  - systemverilog\n"
        "  - rlvr\n"
        "  - dpo\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        f"Prepared for the **White Circle Halo Competition** (`ft-gpt-oss` track, `openai/gpt-oss-20b`).\n\n"
        f"- **Subset**: `{subset}` — {desc}\n"
        f"- **Splits**: {splits_note}\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload Halo-formatted HWE-RL datasets to HuggingFace Hub.")
    ap.add_argument("--namespace", required=True, help="HF username or org (e.g. scarionn).")
    ap.add_argument("--halo-data-dir", type=Path, default=Path("../hwe-rl/halo_formatted"))
    ap.add_argument("--public", action="store_true", help="Make repos public (default: private while working).")
    ap.add_argument("--subsets", default="sft,oss_hw_sft,dpo,dpo_code_gold,offline_grpo,env_rl")
    ap.add_argument("--skip-eval-repo", action="store_true", help="Skip uploading held-out test splits to hwe-rl-halo-eval.")
    args = ap.parse_args()

    api = HfApi()
    wanted = {s.strip() for s in args.subsets.split(",") if s.strip()}

    # 1. Training repos: train.jsonl + validation.jsonl ONLY (keeps test strictly blind!)
    for subset, repo_name, desc in SUBSETS:
        if subset not in wanted:
            continue
        folder = args.halo_data_dir / subset
        if not folder.exists():
            print(f"[upload_to_hf] Skipping missing folder: {folder}")
            continue
        repo_id = f"{args.namespace}/{repo_name}"
        print(f"[upload_to_hf] Creating/updating {repo_id} (private={not args.public})...")
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"hf_stage_{subset}_") as td:
            stage = Path(td)
            for fname in ("train.jsonl", "validation.jsonl"):
                src = folder / fname
                if src.exists():
                    shutil.copy2(src, stage / fname)
            (stage / "README.md").write_text(
                build_card(
                    repo_id,
                    subset,
                    desc,
                    "`train` and `validation` (strictly grouped by `run_id`; held-out `test` lives separately in `hwe-rl-halo-eval`).",
                ),
                encoding="utf-8",
            )
            api.upload_folder(
                folder_path=str(stage),
                repo_id=repo_id,
                repo_type="dataset",
                delete_patterns=["test.jsonl"],
                commit_message=f"Upload HWE-RL Halo {subset} train/validation splits",
            )
        print(f"  done: https://huggingface.co/datasets/{repo_id}")

    # 2. Dedicated blind-eval repo holding all test.jsonl splits
    if not args.skip_eval_repo:
        eval_repo = f"{args.namespace}/hwe-rl-halo-eval"
        print(f"[upload_to_hf] Creating/updating blind eval repo {eval_repo} (private={not args.public})...")
        api.create_repo(repo_id=eval_repo, repo_type="dataset", private=not args.public, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="hf_stage_eval_") as td:
            stage = Path(td)
            copied = []
            for subset, _, _ in SUBSETS:
                src = args.halo_data_dir / subset / "test.jsonl"
                if src.exists():
                    dst = stage / f"{subset}_test.jsonl"
                    shutil.copy2(src, dst)
                    copied.append(dst.name)
            (stage / "README.md").write_text(
                build_card(
                    eval_repo,
                    "held_out_test",
                    "Held-out Tier-1 HWE Bench V2 blind evaluation splits (never used during training or checkpoint selection)",
                    f"Files: {', '.join(copied)}",
                ),
                encoding="utf-8",
            )
            api.upload_folder(
                folder_path=str(stage),
                repo_id=eval_repo,
                repo_type="dataset",
                commit_message="Upload held-out Tier-1 V2 blind test splits",
            )
        print(f"  done: https://huggingface.co/datasets/{eval_repo}")


if __name__ == "__main__":
    main()
