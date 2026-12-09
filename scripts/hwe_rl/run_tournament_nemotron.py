#!/usr/bin/env python3
"""Closed-loop `auto-arch-tournament` runner & RL trajectory harvester for Nemotron-3.5-Lightning.

Connects to any OpenAI-compatible vLLM endpoint (e.g., Modal B200:1 `serve_modal_vllm.py`)
serving Base or Halo-post-trained Nemotron-3.5-Lightning, and runs multi-round evolutionary
RV32IM CPU microarchitecture optimization inside isolated temporary worktrees of
`auto-arch-tournament` with the FULL real EDA verification stack:
  1. `verilator --lint-only -Wall` (~0.03s, interactive tool inside agent loop)
  2. Verilator RVFI trace cosim (`selftest` + `random1..3`) + CoreMark CRC (`~4.5s`, interactive tool)
  3. `riscv-formal` BMC (`ill`, `unique`, `liveness`, `insn`, ~20s)
  4. `yosys` + 3-seed Tang Nano 20K `nextpnr-himbaechel` FPGA P&R + CoreMark iter/s (~2 min)

Records EVERY slot's full multi-turn tool-calling trajectory (`tools`, `messages`, `reasoning_content`,
`tool_calls`, deterministic EDA gate outcome, `reward`, `fmax_mhz`, `cm_per_mhz`, `coremark_iter_s`)
into `trajectories.jsonl` for Halo 1.3.0 SFT/RFT and pure on-policy Offline GRPO.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from eval_hwe_rtl_agent import (
    RTL_AGENT_TOOLS,
    _exec_tool,
    added_lint_off_pragma,
    build_unified_diff,
    call_chat_with_tools,
    has_nontrivial_rtl_change,
    run_verilator_on_dict,
)

TOURNAMENT_TOOLS: list[dict[str, Any]] = RTL_AGENT_TOOLS[:-1] + [
    {
        "type": "function",
        "function": {
            "name": "run_cosim",
            "description": (
                "Build Verilator simulation and run RVFI cosim against Python ISS (`selftest` + `random1..3`) "
                "plus CoreMark CRC validation and cycle count (`--bench --istall --dstall`). Call after run_verilator() passes."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    RTL_AGENT_TOOLS[-1],
]

TOURNAMENT_SYSTEM_PROMPT = (
    "You are an elite RISC-V CPU microarchitect competing in `auto-arch-tournament` on a 5-stage RV32IM CPU "
    "(`rtl/*.sv`) targeting Tang Nano 20K FPGA.\n"
    "Objective: maximize CoreMark iterations/sec (`Fmax_MHz * CoreMark_per_MHz`) while keeping LUT4 <= 10000 "
    "and passing ALL 4 hard EDA gates: Verilator `-Wall`, RVFI cosim + CoreMark CRCs, `riscv-formal` BMC, "
    "and 3-seed FPGA place-and-route.\n"
    "Hard invariants (NEVER violate):\n"
    "- Keep `core` top-level I/O and dual-channel RVFI ports (`io_rvfi_*_0`, `io_rvfi_*_1`, channel-0 older, "
    "no X/Z, `rvfi_order` strictly monotonic +1, illegal opcodes set `rvfi_trap=1`, only `EBREAK` valid in `0x73`).\n"
    "- Edit ONLY files under `rtl/*.sv`.\n"
    "Workflow:\n"
    "1. Use `read_rtl` / `search_rtl` to inspect ONLY the 1-3 relevant `rtl/*.sv` files.\n"
    "2. Make a clean, focused microarchitectural edit via `edit_rtl`.\n"
    "3. Call `run_verilator()` — fix EVERY `%Error`/`%Warning` until PASS.\n"
    "4. Call `run_cosim()` — verify RVFI trace cosim + CoreMark CRCs PASS and check cycle count.\n"
    "5. Once BOTH `run_verilator()` and `run_cosim()` PASS with a real RTL improvement, call `finish(summary)`."
)

SLOT_FOCUS_BRIEFS = [
    (
        "predictor",
        "Reduce CoreMark branch/jump pipeline flush cycles (raise CoreMark/MHz): e.g. backward-taken static branch "
        "prediction, direct JAL/JALR target prediction in IF, or tiny 1-cycle BTB/RAS — with clean RVFI redirect/order handling.",
    ),
    (
        "micro_opt",
        "Raise FPGA Fmax (shorten critical timing path, lower LUT depth): e.g. replace reg_file array with explicit "
        "resettable flops + shallow read muxes, decouple redirect from IF/ID hazard path, split hot/cold ALU ops, or "
        "register critical control/forwarding signals.",
    ),
    (
        "memory",
        "Reduce memory/hazard stalls or critical paths in MEM/EX: e.g. 1-deep store retirement buffer, tighter "
        "load-use forwarding/stall logic, or multi-cycle cold DIV/REM isolation off the main EX critical path.",
    ),
    (
        "structural",
        "Improve area-timing balance (cut LUT4/logic levels to raise nextpnr Fmax): e.g. simplify decoder / "
        "immediate extraction / RVFI order counter segmentation, or optimize ALU/shifter/multiplier mux trees.",
    ),
]


def _eda_env(repo: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    path_parts = [
        "/Users/bonetto/bonetto/riscv-autoarch/.toolchain/oss-cad-suite/bin",
        "/Users/bonetto/bonetto/riscv-autoarch/.toolchain/bin",
        str(repo / ".toolchain" / "oss-cad-suite" / "bin"),
        str(repo / ".toolchain" / "bin"),
        env.get("PATH", ""),
    ]
    env["PATH"] = ":".join(p for p in path_parts if p)
    if extra:
        env.update(extra)
    return env


class IsolatedSlotWorktree:
    """Isolated git worktree of auto-arch-tournament holding a temporary core copy."""

    def __init__(self, repo: Path, base_core: str, rtl_files: dict[str, str], slot_tag: str):
        self.repo = repo.resolve()
        self.base_core = base_core
        self.rtl_files = rtl_files
        self.slot_tag = slot_tag
        self.tmp_dir = Path(tempfile.mkdtemp(prefix=f"aat_{slot_tag}_"))
        self.wt = self.tmp_dir / "wt"
        self.target = f"nemotron_slot"

    def __enter__(self) -> "IsolatedSlotWorktree":
        subprocess.run(
            ["git", "-C", str(self.repo), "worktree", "add", "--detach", str(self.wt), "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        # Symlink shared riscv-formal and prebuilt bench ELFs so formal/cosim/fpga run immediately
        rf_src = self.repo / "formal" / "riscv-formal"
        rf_dst = self.wt / "formal" / "riscv-formal"
        if rf_src.exists():
            if rf_dst.exists() and not rf_dst.is_symlink():
                shutil.rmtree(rf_dst)
            if not rf_dst.exists():
                rf_dst.symlink_to(rf_src)
        for elf in (self.repo / "bench" / "programs").glob("*.elf"):
            dst = self.wt / "bench" / "programs" / elf.name
            if not dst.exists():
                shutil.copy2(elf, dst)

        # Copy base core skeleton into cores/<target>, then overwrite rtl/*.sv with current champion
        dst_core = self.wt / "cores" / self.target
        if dst_core.exists():
            shutil.rmtree(dst_core)
        shutil.copytree(self.repo / "cores" / self.base_core, dst_core, ignore=shutil.ignore_patterns("obj_dir", "generated", "sim_build"))
        self.sync_rtl(self.rtl_files)
        return self

    def sync_rtl(self, cur_rtl: dict[str, str]) -> None:
        rtl_dir = self.wt / "cores" / self.target / "rtl"
        if rtl_dir.exists():
            shutil.rmtree(rtl_dir)
        rtl_dir.mkdir(parents=True, exist_ok=True)
        for rel, body in cur_rtl.items():
            name = rel[len("rtl/") :] if rel.startswith("rtl/") else rel
            fp = rtl_dir / name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")

    def run_cosim_gate(self) -> dict[str, Any]:
        env = _eda_env(self.repo, {
            "RTL_DIR": f"cores/{self.target}/rtl",
            "OBJ_DIR": f"cores/{self.target}/obj_dir",
            "CORE_NAME": self.target,
        })
        # 1. Build cosim binary
        b_proc = subprocess.run(
            ["bash", "test/cosim/build.sh"],
            cwd=self.wt,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if b_proc.returncode != 0:
            err = ((b_proc.stdout or "") + "\n" + (b_proc.stderr or "")).strip()[-1800:]
            return {"passed": False, "stage": "cosim_build", "detail": err}

        # 2. Run official tools.eval.cosim
        c_proc = subprocess.run(
            [sys.executable, "-m", "tools.eval.cosim", str(self.wt), self.target],
            cwd=self.wt,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        out = (c_proc.stdout or "").strip()
        try:
            res = json.loads(out[out.rfind("{") :]) if "{" in out else {"passed": False, "detail": out[-1200:]}
        except Exception:
            res = {"passed": c_proc.returncode == 0, "detail": (out + "\n" + (c_proc.stderr or ""))[-1500:]}
        if not res.get("passed"):
            return {"passed": False, "stage": "cosim", "detail": json.dumps(res)[:1800]}

        # 3. Also grab live CoreMark cycle count (fast ~0.8s!) so the agent sees IPC/CM-per-MHz impact!
        sim_bin = self.wt / "cores" / self.target / "obj_dir" / "cosim_sim"
        cm_elf = self.wt / "bench" / "programs" / "coremark.elf"
        cm_proc = subprocess.run(
            [str(sim_bin), str(cm_elf), "50000000", "--bench", "--istall", "--dstall"],
            cwd=self.wt,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        cycles = None
        m = re.search(r"cycles[=:\s]+(\d+)", (cm_proc.stdout or "") + "\n" + (cm_proc.stderr or ""), re.I)
        if not m:
            try:
                j = json.loads((cm_proc.stdout or "").strip().splitlines()[-1])
                cycles = j.get("cycles") or j.get("bench_cycles")
            except Exception:
                pass
        else:
            cycles = int(m.group(1))
        cm_per_mhz = round(10.0 * 1e6 / cycles, 4) if cycles and cycles > 0 else None
        return {
            "passed": True,
            "elfs_tested": res.get("elfs_tested", 5),
            "coremark_cycles": cycles,
            "cm_per_mhz": cm_per_mhz,
        }

    def run_formal_gate(self) -> dict[str, Any]:
        env = _eda_env(self.repo)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "tools.eval.formal", str(self.wt), self.target],
                cwd=self.wt,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "detail": "formal timeout (240s)"}
        out = (proc.stdout or "").strip()
        try:
            res = json.loads(out[out.rfind("{") :]) if "{" in out else {"passed": proc.returncode == 0, "detail": out[-1000:]}
        except Exception:
            res = {"passed": proc.returncode == 0, "detail": (out + "\n" + (proc.stderr or ""))[-1200:]}
        return res

    def run_fpga_gate(self) -> dict[str, Any]:
        env = _eda_env(self.repo, {
            "RTL_DIR": f"cores/{self.target}/rtl",
            "GEN_DIR": f"cores/{self.target}/generated",
            "CORE_NAME": self.target,
        })
        (self.wt / "cores" / self.target / "generated").mkdir(parents=True, exist_ok=True)
        # 1. Yosys synthesis
        y_proc = subprocess.run(
            ["yosys", "-c", "fpga/scripts/synth.tcl"],
            cwd=self.wt,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if y_proc.returncode != 0:
            return {"passed": False, "stage": "yosys", "detail": ((y_proc.stdout or "") + "\n" + (y_proc.stderr or ""))[-1200:]}
        # 2. 3-seed nextpnr-himbaechel + CoreMark iter/s
        try:
            f_proc = subprocess.run(
                [sys.executable, "-m", "tools.eval.fpga", str(self.wt), self.target],
                cwd=self.wt,
                env=env,
                capture_output=True,
                text=True,
                timeout=360,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "stage": "fpga", "detail": "fpga timeout (360s)"}
        out = (f_proc.stdout or "").strip()
        try:
            res = json.loads(out[out.rfind("{") :]) if "{" in out else {"placement_failed": True, "detail": out[-1200:]}
        except Exception:
            res = {"placement_failed": True, "detail": (out + "\n" + (f_proc.stderr or ""))[-1200:]}
        res["passed"] = (f_proc.returncode == 0) and (not res.get("placement_failed", True)) and float(res.get("fitness") or 0) > 0
        res["coremark_iter_s"] = float(res.get("fitness") or 0.0)
        cyc = int(res.get("cycles") or 0)
        iters = int(res.get("iterations") or 10)
        res["coremark_per_mhz"] = round(iters * 1e6 / cyc, 4) if cyc > 0 else 0.0
        return res

    def __exit__(self, exc_type, exc, tb) -> None:
        subprocess.run(
            ["git", "-C", str(self.repo), "worktree", "remove", "--force", str(self.wt)],
            capture_output=True,
        )
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


def run_tournament_slot(
    *,
    repo: Path,
    base_core: str,
    champion_rtl: dict[str, str],
    champion_metrics: dict[str, Any],
    lessons: list[str],
    round_idx: int,
    slot_idx: int,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    temperature: float,
    max_turns: int,
    max_tokens: int,
    skip_fpga: bool = False,
) -> dict[str, Any]:
    cat, focus_brief = SLOT_FOCUS_BRIEFS[slot_idx % len(SLOT_FOCUS_BRIEFS)]
    manifest_lines = [f"- `{fn}` ({len(body.splitlines())} lines)" for fn, body in sorted(champion_rtl.items())]
    lessons_block = "\n".join(f"- {x}" for x in lessons[-6:]) if lessons else "- Initial baseline round (no prior attempts yet)."
    user_msg = (
        f"## `auto-arch-tournament` Round {round_idx} / Slot {slot_idx} (`{cat}`)\n"
        f"**Current Champion Metrics**: "
        f"CoreMark = **{champion_metrics['coremark_iter_s']:.2f} iter/s** "
        f"(Fmax = {champion_metrics['fmax_mhz']:.2f} MHz, CM/MHz = {champion_metrics['cm_per_mhz']:.4f}, "
        f"LUT4 = {champion_metrics['lut4']})\n\n"
        f"### Target Focus (`{cat}`)\n{focus_brief}\n\n"
        f"### Recent Tournament Lessons\n{lessons_block}\n\n"
        f"### Available RTL Files (`rtl/*.sv`)\n" + "\n".join(manifest_lines) + "\n\n"
        "Inspect the relevant RTL file(s) with `read_rtl`/`search_rtl`, apply a focused surgical optimization via "
        "`edit_rtl`, verify `run_verilator()` PASS and `run_cosim()` PASS, then call `finish`."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": TOURNAMENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    cur_rtl = dict(champion_rtl)
    turns = 0
    tool_calls = 0
    total_tokens = 0
    cosim_cache: dict[str, Any] | None = None
    t0 = time.monotonic()

    with IsolatedSlotWorktree(repo, base_core, cur_rtl, f"r{round_idx}s{slot_idx}") as wt:
        for turn in range(max_turns):
            turns = turn + 1
            try:
                resp = call_chat_with_tools(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=messages,
                    tools=TOURNAMENT_TOOLS,
                    seed=seed + turn * 23,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=240.0,
                )
            except Exception as exc:
                messages.append({"role": "assistant", "content": f"[API_ERROR: {type(exc).__name__}: {exc}]"})
                break

            total_tokens += resp["completion_tokens"]
            asst_msg: dict[str, Any] = {"role": "assistant", "content": resp["content"]}
            if resp["reasoning"]:
                asst_msg["reasoning_content"] = resp["reasoning"]

            tcs = resp["tool_calls"]
            if not tcs:
                messages.append(asst_msg)
                break

            norm_tcs = []
            for idx, tc in enumerate(tcs):
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    arg_dict = raw_args
                else:
                    try:
                        arg_dict = json.loads(raw_args or "{}")
                        if not isinstance(arg_dict, dict):
                            arg_dict = {}
                    except Exception:
                        arg_dict = {}
                norm_tcs.append(
                    {
                        "id": tc.get("id") or f"call_{turn}_{idx}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": json.dumps(arg_dict, ensure_ascii=False)},
                    }
                )
            asst_msg["tool_calls"] = norm_tcs
            messages.append(asst_msg)

            stop = False
            for tc in norm_tcs:
                tool_calls += 1
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"]["arguments"])
                if fn_name == "run_cosim":
                    ok_lint, lint_out = run_verilator_on_dict(cur_rtl)
                    if not ok_lint:
                        tool_out = f"BLOCKED: run_verilator() failed first — fix lint errors before cosim:\n{lint_out[:1200]}"
                    else:
                        wt.sync_rtl(cur_rtl)
                        cosim_cache = wt.run_cosim_gate()
                        if cosim_cache.get("passed"):
                            tool_out = (
                                f"PASS: RVFI cosim ({cosim_cache.get('elfs_tested')} ELFs) + CoreMark CRC clean! "
                                f"cycles={cosim_cache.get('coremark_cycles')}, cm_per_mhz={cosim_cache.get('cm_per_mhz')} "
                                f"(champion cm_per_mhz={champion_metrics['cm_per_mhz']:.4f})."
                            )
                        else:
                            tool_out = f"FAIL ({cosim_cache.get('stage')}): {cosim_cache.get('detail', '')[:1600]}"
                else:
                    tool_out, meta = _exec_tool(fn_name, fn_args, cur_rtl, champion_rtl)
                    if meta["edited"]:
                        cosim_cache = None
                    if meta["done"]:
                        stop = True
                messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn_name, "content": tool_out})
            if stop:
                break

        # --- Final Official 4-Stage EDA Gate ---
        rtl_changed = has_nontrivial_rtl_change(champion_rtl, cur_rtl)
        pragma_hack = added_lint_off_pragma(champion_rtl, cur_rtl)
        if pragma_hack:
            rtl_changed = False
        lint_ok, lint_diag = (run_verilator_on_dict(cur_rtl) if rtl_changed else (False, "forbidden_lint_off" if pragma_hack else "no_rtl_change"))
        cosim_res: dict[str, Any] = {"passed": False}
        formal_res: dict[str, Any] = {"passed": False}
        fpga_res: dict[str, Any] = {"passed": False}
        gate = "no_rtl_change" if not rtl_changed else "lint_failed"

        if rtl_changed and lint_ok:
            gate = "lint_passed"
            wt.sync_rtl(cur_rtl)
            cosim_res = cosim_cache if (cosim_cache and cosim_cache.get("passed")) else wt.run_cosim_gate()
            if cosim_res.get("passed"):
                gate = "cosim_passed"
                formal_res = wt.run_formal_gate()
                if formal_res.get("passed"):
                    gate = "formal_passed"
                    if not skip_fpga:
                        fpga_res = wt.run_fpga_gate()
                        if fpga_res.get("passed") and (fpga_res.get("coremark_iter_s") or 0) > 0:
                            gate = "fpga_passed"

    # Compute dense multi-gate reward in [0.0, 1.0]
    beat_champion = False
    new_iter_s = float(fpga_res.get("coremark_iter_s") or 0.0)
    new_fmax = float(fpga_res.get("fmax_mhz") or 0.0)
    new_cm_mhz = float(fpga_res.get("coremark_per_mhz") or cosim_res.get("cm_per_mhz") or 0.0)
    new_lut4 = int(fpga_res.get("lut4") or 0)
    if gate == "fpga_passed" and new_iter_s > champion_metrics["coremark_iter_s"] and (new_lut4 == 0 or new_lut4 <= 10500):
        beat_champion = True
        gate = "beat_champion"

    reward_by_gate = {
        "no_rtl_change": 0.0,
        "lint_failed": 0.05,
        "lint_passed": 0.25,
        "cosim_passed": 0.55,
        "formal_passed": 0.78,
        "fpga_passed": 0.88,
        "beat_champion": 1.00,
    }
    reward = reward_by_gate.get(gate, 0.0)
    diff_txt = build_unified_diff(champion_rtl, cur_rtl) if rtl_changed else ""
    summary_lesson = (
        f"R{round_idx}S{slot_idx}({cat}): gate={gate} "
        + (f"iter/s={new_iter_s:.2f} Fmax={new_fmax:.1f}MHz CM/MHz={new_cm_mhz:.3f} LUT4={new_lut4}" if new_iter_s > 0 else f"diag={(lint_diag if not lint_ok else str(cosim_res.get('detail') or formal_res.get('failed') or ''))[:140]}")
    )

    return {
        "round": round_idx,
        "slot": slot_idx,
        "category": cat,
        "model": model,
        "turns": turns,
        "tool_calls": tool_calls,
        "completion_tokens": total_tokens,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "rtl_changed": rtl_changed,
        "lint_passed": lint_ok,
        "cosim_passed": bool(cosim_res.get("passed")),
        "formal_passed": bool(formal_res.get("passed")),
        "fpga_passed": bool(fpga_res.get("passed")),
        "beat_champion": beat_champion,
        "gate": gate,
        "reward": reward,
        "coremark_iter_s": new_iter_s,
        "fmax_mhz": new_fmax,
        "cm_per_mhz": new_cm_mhz,
        "lut4": new_lut4,
        "lesson": summary_lesson,
        "diff": diff_txt,
        "final_rtl": cur_rtl if beat_champion else None,
        "tools": json.dumps(TOURNAMENT_TOOLS, ensure_ascii=False),
        "messages": messages,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run closed-loop auto-arch-tournament with Nemotron via vLLM.")
    ap.add_argument("--tournament-repo", type=Path, default=Path("/Users/bonetto/bonetto/auto-arch-tournament"))
    ap.add_argument("--base-core", default="baseline")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="nemotron")
    ap.add_argument("--api-key-env", default="EVAL_API_KEY")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-fpga", action="store_true", help="Stop after formal gate (fast harvest mode).")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    base_rtl_dir = args.tournament_repo / "cores" / args.base_core / "rtl"
    champion_rtl = {f"rtl/{p.name}": p.read_text(encoding="utf-8") for p in sorted(base_rtl_dir.glob("*.sv"))}
    champion_metrics = {
        "coremark_iter_s": 301.04,
        "fmax_mhz": 135.21,
        "cm_per_mhz": 2.2264,
        "lut4": 9880,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    traj_path = args.output_dir / "trajectories.jsonl"
    log_path = args.output_dir / "tournament_log.jsonl"
    lessons: list[str] = []
    all_slots: list[dict[str, Any]] = []

    print(
        f"[tournament] model={args.model} base={args.base_core} ({len(champion_rtl)} sv files) "
        f"rounds={args.rounds} slots={args.slots} baseline={champion_metrics['coremark_iter_s']} iter/s",
        flush=True,
    )

    for r_idx in range(1, args.rounds + 1):
        print(f"\n=== ROUND {r_idx}/{args.rounds} (champion={champion_metrics['coremark_iter_s']:.2f} iter/s) ===", flush=True)
        round_results: list[dict[str, Any]] = []
        for s_idx in range(args.slots):
            res = run_tournament_slot(
                repo=args.tournament_repo,
                base_core=args.base_core,
                champion_rtl=champion_rtl,
                champion_metrics=champion_metrics,
                lessons=lessons,
                round_idx=r_idx,
                slot_idx=s_idx,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                seed=args.seed + r_idx * 100 + s_idx * 7,
                temperature=args.temperature,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                skip_fpga=args.skip_fpga,
            )
            round_results.append(res)
            all_slots.append(res)
            lessons.append(res["lesson"])
            print(
                f"  R{r_idx}S{s_idx} [{res['category']}]: gate={res['gate']} r={res['reward']:.2f} "
                f"turns={res['turns']} tc={res['tool_calls']} tok={res['completion_tokens']} "
                f"t={res['elapsed_s']}s iter/s={res['coremark_iter_s']:.2f} Fmax={res['fmax_mhz']:.1f}",
                flush=True,
            )
            with traj_path.open("a", encoding="utf-8") as tfh:
                rec = {k: v for k, v in res.items() if k != "final_rtl"}
                tfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with log_path.open("a", encoding="utf-8") as lfh:
                slim = {k: v for k, v in res.items() if k not in ("messages", "tools", "diff", "final_rtl")}
                lfh.write(json.dumps(slim, ensure_ascii=False) + "\n")

        # Promote best winning slot of the round
        winners = [x for x in round_results if x["beat_champion"] and x["final_rtl"] is not None]
        if winners:
            best = max(winners, key=lambda x: x["coremark_iter_s"])
            champion_rtl = best["final_rtl"]
            champion_metrics = {
                "coremark_iter_s": best["coremark_iter_s"],
                "fmax_mhz": best["fmax_mhz"],
                "cm_per_mhz": best["cm_per_mhz"],
                "lut4": best["lut4"],
            }
            best_dir = args.output_dir / f"champion_r{r_idx}"
            best_dir.mkdir(parents=True, exist_ok=True)
            for rel, body in champion_rtl.items():
                (best_dir / Path(rel).name).write_text(body, encoding="utf-8")
            print(
                f"  >>> NEW CHAMPION R{r_idx}S{best['slot']} ({best['category']}): "
                f"{champion_metrics['coremark_iter_s']:.2f} iter/s (Fmax={champion_metrics['fmax_mhz']:.2f} MHz, "
                f"CM/MHz={champion_metrics['cm_per_mhz']:.4f}, LUT4={champion_metrics['lut4']})",
                flush=True,
            )

    n = max(1, len(all_slots))
    summary = {
        "model": args.model,
        "base_core": args.base_core,
        "rounds": args.rounds,
        "slots_per_round": args.slots,
        "total_slots": len(all_slots),
        "baseline_iter_s": 301.04,
        "final_champion_metrics": champion_metrics,
        "edit_rate": round(sum(x["rtl_changed"] for x in all_slots) / n, 4),
        "lint_pass_rate": round(sum(x["lint_passed"] for x in all_slots) / n, 4),
        "cosim_pass_rate": round(sum(x["cosim_passed"] for x in all_slots) / n, 4),
        "formal_pass_rate": round(sum(x["formal_passed"] for x in all_slots) / n, 4),
        "fpga_pass_rate": round(sum(x["fpga_passed"] for x in all_slots) / n, 4),
        "beat_champion_count": sum(x["beat_champion"] for x in all_slots),
        "mean_reward": round(sum(x["reward"] for x in all_slots) / n, 4),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n[tournament] SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
