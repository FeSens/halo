#!/usr/bin/env python3
"""Deterministic EDA grading driver invoked by HweRtlEnvironment for lint_cosim / full verification.

Runs inside an isolated sandbox (bubblewrap or Modal) against a candidate RV32IM RTL directory
and prints machine-parseable `FITNESS_ITER_S=<float>` and `LUT4=<int>` lines (or `PNR_FAILED`).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_CYCLES_RE = re.compile(r"(?:coremark_cycles|cycles)\s*[:=]\s*([0-9]+)", re.I)
_FMAX_RE = re.compile(r"Max frequency for clock[^:]*:\s*([0-9]+(?:\.[0-9]+)?)\s*MHz", re.I)
_LUT4_RE = re.compile(r"LUT4\s*:\s*([0-9]+)\s*/\s*20736", re.I)
_FITNESS_LINE_RE = re.compile(r"FITNESS_ITER_S\s*=\s*([0-9]+(?:\.[0-9]+)?)")
_LUT_LINE_RE = re.compile(r"LUT4\s*=\s*([0-9]+)")


def run_verilator_lint(rtl_dir: Path, timeout: int) -> tuple[bool, str]:
    verilator = shutil.which("verilator")
    if not verilator:
        return False, "verilator not found on PATH"
    sv_files = sorted(rtl_dir.glob("*.sv"))
    pkg = rtl_dir / "core_pkg.sv"
    if pkg in sv_files:
        sv_files = [pkg, *(p for p in sv_files if p != pkg)]
    proc = subprocess.run(
        [verilator, "--lint-only", "-Wall", "-Wno-MULTITOP", "-sv", f"+incdir+{rtl_dir}", *(str(p) for p in sv_files)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()


def run_harness_cosim(harness_root: Path, rtl_dir: Path, timeout: int) -> tuple[bool, int | None, str]:
    cosim_script = harness_root / "test/cosim/run_cosim.py"
    if not cosim_script.exists():
        return False, None, f"missing cosim harness: {cosim_script}"
    proc = subprocess.run(
        [sys.executable, str(cosim_script), "--rtl-dir", str(rtl_dir)],
        cwd=str(harness_root),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return False, None, out
    m_fit = _FITNESS_LINE_RE.search(out)
    if m_fit:
        print(f"FITNESS_ITER_S={m_fit.group(1)}")
    m_lut = _LUT_LINE_RE.search(out)
    if m_lut:
        print(f"LUT4={m_lut.group(1)}")
    m_cyc = _CYCLES_RE.search(out)
    cycles = int(m_cyc.group(1)) if m_cyc else None
    return True, cycles, out


def run_harness_pnr(harness_root: Path, rtl_dir: Path, timeout: int) -> tuple[bool, float | None, int | None, str]:
    pnr_script = harness_root / "synth/run_timing.sh"
    if not pnr_script.exists():
        return False, None, None, f"missing timing harness: {pnr_script}"
    env = {**os.environ, "RTL_DIR": str(rtl_dir)}
    proc = subprocess.run(
        ["bash", str(pnr_script)],
        cwd=str(harness_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return False, None, None, out
    m_fmax = _FMAX_RE.search(out)
    m_lut = _LUT4_RE.search(out)
    fmax = float(m_fmax.group(1)) if m_fmax else None
    lut4 = int(m_lut.group(1)) if m_lut else None
    return fmax is not None, fmax, lut4, out


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic HWE RTL grader for Halo HweRtlEnvironment.")
    ap.add_argument("--rtl-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("lint", "lint_formal", "lint_cosim", "full"), default="lint_cosim")
    ap.add_argument("--harness-root", type=Path, default=Path("/opt/hwe-harness"))
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    ok, lint_log = run_verilator_lint(args.rtl_dir.resolve(), timeout=min(args.timeout, 90))
    if not ok:
        print(f"LINT_FAILED\n{lint_log[:2000]}", file=sys.stderr)
        raise SystemExit(1)
    if args.mode == "lint":
        print("LINT_OK")
        return

    ok_cosim, cycles, cosim_out = run_harness_cosim(args.harness_root, args.rtl_dir.resolve(), timeout=args.timeout)
    if not ok_cosim:
        print(f"COSIM_FAILED\n{cosim_out[-2000:]}", file=sys.stderr)
        raise SystemExit(2)

    if args.mode == "full":
        ok_pnr, fmax_mhz, lut4, pnr_out = run_harness_pnr(args.harness_root, args.rtl_dir.resolve(), timeout=args.timeout)
        if not ok_pnr or fmax_mhz is None:
            print(f"PNR_FAILED\n{pnr_out[-2000:]}", file=sys.stderr)
            raise SystemExit(3)
        if lut4 is not None:
            print(f"LUT4={lut4}")
        if cycles and cycles > 0:
            fitness = (fmax_mhz * 1e6) / float(cycles)
            print(f"FITNESS_ITER_S={fitness:.6f}")


if __name__ == "__main__":
    main()
