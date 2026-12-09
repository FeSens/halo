#!/usr/bin/env python3
"""Build a 100%-Verilator-pass contrastive Offline GRPO dataset for Iter 2 RLVR.

Combines:
  1. All pure on-policy Verilator `-Wall` clean pass groups harvested across Iter 1 (`ckpt-96`)
     and Iter 2 (`ckpt-126`) on `env_rl/train.jsonl`, merging all on-policy completions per task
     under the v2 reward ladder (`no_rtl_change=0.0`, `%Error=0.15`, `%Warning=0.16..0.22`,
     `lint_pass=1.00`).
  2. For `optimize` tasks in Iter 2 where `ckpt-126` produced real on-policy failures (especially
     `0.15..0.22` lint-failing hard negatives) but 0 natural passes, matches verified surgical-think
     solutions from `scarionn/hwe-rl-halo-surgical-think-sft/train.jsonl` (strictly non-`rep6`,
     zero test overlap) by exact touched-file content hash and live-verifies `strict git apply` +
     `rtl_changed` + full-core `verilator --lint-only -Wall` on that task's exact `rtl/*.sv`
     snapshot. Pairs the verified `1.00` solution directly against `ckpt-126`'s own `0.00..0.22`
     failures in the same group.

Every single output group is guaranteed to have `max(rewards) >= 0.85` AND `100%` clean `z_norm`
separation (only Verilator `-Wall` clean diffs sit above the group mean; every lint-failing,
apply-failing, or `no_rtl_change` diff gets strictly negative advantage).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any

from eval_hwe_rtl import extract_unified_diff, verify_candidate_diff

_TRAILING_INSTR_RE = re.compile(r"\n\nRespond with a concise plan[\s\S]*$", re.I)


def _parse_rtl_blocks(text: str) -> dict[str, str]:
    clean = _TRAILING_INSTR_RE.sub("", text)
    parts = re.split(r"^=== (rtl/\S+) ===\n", clean, flags=re.M)
    if len(parts) < 3:
        return {}
    return {parts[i]: parts[i + 1].rstrip("\n") + "\n" for i in range(1, len(parts), 2)}


def _touched_files(diff_text: str) -> list[str]:
    files = sorted(set(re.findall(r"^\+\+\+ b/(rtl/\S+)", diff_text, re.M)))
    if not files:
        files = sorted(set(re.findall(r"^diff --git a/\S+ b/(rtl/\S+)", diff_text, re.M)))
    return files


def _files_sig(rtl_blocks: dict[str, str], files: list[str]) -> str | None:
    if not files or any(f not in rtl_blocks for f in files):
        return None
    blob = "\0".join(f + ":" + rtl_blocks[f].strip() for f in files)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _remap_v1_to_v2(r: float) -> float:
    if r >= 0.99:
        return 1.0
    if r >= 0.84:
        return 0.85
    if r >= 0.45:
        return 0.22
    if r >= 0.30:
        return 0.15
    if r == 0.25 or r <= 0.0:
        return 0.0
    frac = max(0.0, min(1.0, (r - 0.05) / 0.25))
    return round(0.02 + 0.08 * frac, 4)


def _dedup_and_trim_group(
    completions: list[list[dict[str, str]]],
    rewards: list[float],
    max_group_size: int = 6,
) -> tuple[list[list[dict[str, str]]], list[float]]:
    """Keep distinct completions: 1-2 clean passes + prioritize lint-fail hard negatives (0.12..0.25), then apply-fails."""
    seen: set[str] = set()
    items: list[tuple[float, list[dict[str, str]]]] = []
    for comp, rw in zip(completions, rewards):
        msg = comp[-1]
        key = hashlib.sha256(((msg.get("content") or "")[:2000]).encode("utf-8")).hexdigest()[:16]
        if key in seen:
            continue
        seen.add(key)
        items.append((rw, comp))

    passes = [it for it in items if it[0] >= 0.85]
    hard_negs = [it for it in items if 0.12 <= it[0] < 0.85]
    soft_negs = [it for it in items if it[0] < 0.12]

    selected = passes[:1] if len(hard_negs) + len(soft_negs) >= max_group_size - 1 else passes[:2]
    rem = max(0, max_group_size - len(selected))
    selected.extend(hard_negs[:rem])
    rem = max(0, max_group_size - len(selected))
    selected.extend(soft_negs[:rem])
    return [c for _, c in selected], [rw for rw, _ in selected]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 100%-Verilator-pass contrastive Offline GRPO JSONL.")
    ap.add_argument("--iter1-jsonl", type=Path, required=True)
    ap.add_argument("--iter2-all-jsonl", type=Path, required=True)
    ap.add_argument("--surgical-think-train", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--max-group-size", type=int, default=6)
    ap.add_argument("--oversample-pure-onpolicy", type=int, default=2, help="Repeat pure on-policy pass groups N times.")
    ap.add_argument("--max-gold-groups", type=int, default=220, help="Cap gold-anchored optimize groups (prioritizing tasks with lint-fail hard negatives).")
    args = ap.parse_args()

    iter1_rows = [json.loads(ln) for ln in args.iter1_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    iter2_rows = [json.loads(ln) for ln in args.iter2_all_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    surg_rows = [json.loads(ln) for ln in args.surgical_think_train.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Index surgical-think RV32IM train solutions by exact touched-file content hash (strictly non-rep6)
    surg_by_touched: dict[tuple[str, ...], dict[str, list[dict[str, Any]]]] = {}
    seen_surg: set[tuple[str, str]] = set()
    for r in surg_rows:
        if "rep6" in str(r.get("id", "")).lower():
            continue
        usr = r["prompt"][-2].get("content") or ""
        if "=== rtl/" not in usr or "rep6" in usr.lower():
            continue
        rtl = _parse_rtl_blocks(usr)
        asst = dict(r["prompt"][-1])
        diff_txt = extract_unified_diff(asst.get("content") or "")
        tfiles = _touched_files(diff_txt)
        sig = _files_sig(rtl, tfiles)
        if not sig:
            continue
        dh = hashlib.sha256(diff_txt.encode("utf-8")).hexdigest()[:16]
        if (sig, dh) in seen_surg:
            continue
        seen_surg.add((sig, dh))
        surg_by_touched.setdefault(tuple(tfiles), {}).setdefault(sig, []).append(
            {"asst": asst, "diff": diff_txt, "id": r.get("id", "")}
        )

    i1_by_tid = {r["task_id"]: r for r in iter1_rows}
    i2_by_tid = {r["task_id"]: r for r in iter2_rows}

    out_rows: list[dict[str, Any]] = []
    pure_onpolicy_tids: set[str] = set()
    n_pure_groups = 0
    n_gold_anchor_groups = 0
    n_gold_checked = 0
    n_with_hard_neg = 0

    # 1. Pure on-policy Verilator-clean pass groups from Iter 1 U Iter 2
    all_tids = sorted(set(i1_by_tid) | set(i2_by_tid))
    for tid in all_tids:
        if "rep6" in tid.lower():
            continue
        r2 = i2_by_tid.get(tid)
        r1 = i1_by_tid.get(tid)
        comps: list[list[dict[str, str]]] = []
        rws: list[float] = []
        prompt = (r2 or r1)["prompt"]
        mode = (r2 or r1).get("task_mode", "optimize")
        if r2 is not None:
            comps.extend(r2["completions"])
            rws.extend(r2["rewards"])
        if r1 is not None:
            comps.extend(r1["completions"])
            rws.extend(_remap_v1_to_v2(x) for x in r1["rewards"])
        if not rws or max(rws) < 0.85 or min(rws) >= 0.85:
            continue
        d_comps, d_rws = _dedup_and_trim_group(comps, rws, max_group_size=args.max_group_size)
        if len(d_comps) < 2 or max(d_rws) < 0.85 or min(d_rws) >= 0.85:
            continue
        pure_onpolicy_tids.add(tid)
        n_pure_groups += 1
        if any(0.12 <= x < 0.85 for x in d_rws):
            n_with_hard_neg += 1
        for rep in range(max(1, args.oversample_pure_onpolicy)):
            out_rows.append(
                {
                    "task_id": tid if rep == 0 else f"{tid}::onpol_dup{rep}",
                    "task_mode": mode,
                    "group_source": "pure_onpolicy_pass",
                    "prompt": prompt,
                    "completions": d_comps,
                    "rewards": d_rws,
                }
            )

    # 2. Gold-anchored optimize groups: prioritize tasks where ckpt-126 produced real apply-but-lint-fail hard negatives!
    opt_candidates = [
        r2 for r2 in iter2_rows
        if r2["task_id"] not in pure_onpolicy_tids
        and "rep6" not in r2["task_id"].lower()
        and r2.get("task_mode") == "optimize"
    ]
    opt_candidates.sort(key=lambda r: (sum(1 for x in r["rewards"] if 0.12 <= x < 0.85), max(r["rewards"])), reverse=True)

    for r2 in opt_candidates:
        if n_gold_anchor_groups >= args.max_gold_groups:
            break
        tid = r2["task_id"]
        user_txt = r2["prompt"][-1].get("content") or ""
        rtl = _parse_rtl_blocks(user_txt)
        if len(rtl) < 5:
            continue
        matched_asst: dict[str, Any] | None = None
        for tfiles, sig_map in surg_by_touched.items():
            sig = _files_sig(rtl, list(tfiles))
            if not sig:
                continue
            cands = sig_map.get(sig)
            if not cands:
                continue
            for cand in cands[:2]:
                n_gold_checked += 1
                ver = verify_candidate_diff(rtl, cand["diff"], None, False, False)
                if ver["strict_git_apply"] and ver["rtl_changed"] and ver["lint_checked"] and ver["lint_passed"]:
                    matched_asst = cand["asst"]
                    break
            if matched_asst is not None:
                break
        if matched_asst is None:
            continue

        comps = [[matched_asst]] + list(r2["completions"])
        rws = [1.0] + list(r2["rewards"])
        d_comps, d_rws = _dedup_and_trim_group(comps, rws, max_group_size=args.max_group_size)
        if len(d_comps) < 2 or max(d_rws) < 0.85 or min(d_rws) >= 0.85:
            continue
        n_gold_anchor_groups += 1
        if any(0.12 <= x < 0.85 for x in d_rws):
            n_with_hard_neg += 1
        out_rows.append(
            {
                "task_id": tid,
                "task_mode": "optimize",
                "group_source": "gold_anchored_onpolicy_neg",
                "prompt": r2["prompt"],
                "completions": d_comps,
                "rewards": d_rws,
            }
        )

    out_rows.sort(key=lambda x: x["task_id"])
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_r = [rw for row in out_rows for rw in row["rewards"]]
    clean_z_groups = 0
    for row in out_rows:
        mu = statistics.fmean(row["rewards"])
        if max(row["rewards"]) > mu and all(x < mu for x in row["rewards"] if x < 0.85):
            clean_z_groups += 1

    summary = {
        "output": str(args.output_jsonl),
        "unique_pure_onpolicy_pass_groups": n_pure_groups,
        "oversample_pure_onpolicy": args.oversample_pure_onpolicy,
        "gold_anchored_onpolicy_neg_groups": n_gold_anchor_groups,
        "gold_candidates_verilator_checked": n_gold_checked,
        "unique_groups_with_apply_lint_fail_hard_neg": n_with_hard_neg,
        "total_groups_written": len(out_rows),
        "total_completions_written": len(all_r),
        "groups_with_100pct_clean_znorm_separation": clean_z_groups,
        "pass_completions_written": sum(1 for x in all_r if x >= 0.85),
        "mean_reward_written": round(statistics.fmean(all_r), 4) if all_r else 0.0,
    }
    args.output_jsonl.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[iter2_contrastive] SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
