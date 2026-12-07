"""Multi-turn RISC-V RTL optimization and log-driven repair environment backed by a Halo :class:`SandboxExecutor`,
grading final SystemVerilog snapshots through Verilator lint, optional riscv-formal BMC, cosim, and FPGA timing."""

import json
import logging
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from halo.config_validation import require_finite
from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import EnvStep, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.tools.toolsets import build_session_bash_tools

logger = logging.getLogger(__name__)

_ACTIVE_RTL_SESSION: ContextVar[SandboxSession | None] = ContextVar("hwe_rtl_active_session", default=None)

RTL_ROOT = "cores/bench/rtl"
ALLOWED_WRITE_PREFIXES = (
    "cores/bench/rtl/",
    "cores/bench/test/",
    "implementation_notes.md",
    "cores/bench/implementation_notes.md",
)
VALID_VERIFICATION_LEVELS = ("lint", "lint_formal", "lint_cosim", "full")

V2_ACCEPT_MARGIN_LN = 0.045
GW2A_LUT4_BUDGET = 20736

_FITNESS_RE = re.compile(r"FITNESS_ITER_S\s*=\s*([0-9]+(?:\.[0-9]+)?)")
_LUT4_RE = re.compile(r"LUT4\s*=\s*([0-9]+)")


def _normalize_rtl_path(path: str) -> str:
    clean = path.replace("\\", "/").lstrip("./")
    if clean.startswith("rtl/"):
        return f"cores/bench/{clean}"
    return clean


def _is_allowed_rtl_write(path: str) -> bool:
    norm = _normalize_rtl_path(path)
    return ".." not in norm.split("/") and any(norm == p or norm.startswith(p) for p in ALLOWED_WRITE_PREFIXES)


def _require_rtl_session() -> SandboxSession:
    session = _ACTIVE_RTL_SESSION.get()
    if session is None:
        raise SandboxInfraError("no active sandbox session for this episode")
    return session


def _edit_session_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    """Apply an exact string replacement inside the active episode's RTL workspace."""
    session = _require_rtl_session()
    norm = _normalize_rtl_path(path)
    if not _is_allowed_rtl_write(norm):
        return f"error: writing outside allowed RTL/test paths is forbidden ({norm!r})"
    current = session.read_file(norm)
    if current is None:
        return f"error: file not found: {norm}"
    if old_string not in current:
        return f"error: old_string not found in {norm}"
    if not replace_all and current.count(old_string) > 1:
        return f"error: old_string matches multiple locations in {norm}; provide more context or set replace_all=true"
    updated = current.replace(old_string, new_string) if replace_all else current.replace(old_string, new_string, 1)
    session.write_file(norm, updated)
    return f"ok: edited {norm} ({len(updated)} chars)"


def _read_session_file(path: str, line_start: int | None = None, line_end: int | None = None) -> str:
    """Read a workspace file, optionally slicing a 1-indexed line range."""
    session = _require_rtl_session()
    norm = _normalize_rtl_path(path)
    content = session.read_file(norm)
    if content is None:
        return f"Error: File not found: {norm}"
    if line_start is not None or line_end is not None:
        lines = content.splitlines()
        s_idx = max(1, int(line_start or 1))
        e_idx = min(len(lines), int(line_end or len(lines)))
        return "\n".join(f"{i}: {lines[i - 1]}" for i in range(s_idx, e_idx + 1)) or "(empty line range)"
    return content


def _write_session_file(path: str, content: str) -> str:
    """Write an RTL or test file inside the workspace allowlist."""
    session = _require_rtl_session()
    norm = _normalize_rtl_path(path)
    if not _is_allowed_rtl_write(norm):
        return f"error: writing outside allowed RTL/test paths is forbidden ({norm!r})"
    session.write_file(norm, content)
    return f"Successfully wrote {len(content)} bytes to {norm}"


def _list_session_files(directory: str = "") -> str:
    """List workspace files optionally filtered by a path prefix."""
    session = _require_rtl_session()
    prefix = _normalize_rtl_path(directory) if directory else ""
    names = [f for f in session.list_files() if f.startswith(prefix)]
    return "\n".join(names) if names else "No files found"


def _build_rtl_file_and_edit_tools() -> NativeToolRegistry:
    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="read_file",
            description="Read a workspace file (optionally a 1-indexed line range via line_start and line_end).",
            parameters=[
                ToolParameter(name="path", type="string", description="Workspace-relative path to read."),
                ToolParameter(name="line_start", type="integer", description="Optional 1-based start line.", required=False),
                ToolParameter(name="line_end", type="integer", description="Optional 1-based inclusive end line.", required=False),
            ],
            handler=_read_session_file,
        )
    )
    registry.register(
        NativeTool(
            name="write_file",
            description="Write a SystemVerilog RTL or test file under cores/bench/rtl/ or cores/bench/test/.",
            parameters=[
                ToolParameter(name="path", type="string", description="Workspace-relative path to write."),
                ToolParameter(name="content", type="string", description="Complete file content to write."),
            ],
            handler=_write_session_file,
        )
    )
    registry.register(
        NativeTool(
            name="list_files",
            description="List files in the workspace (optionally filtered by a path prefix).",
            parameters=[
                ToolParameter(name="directory", type="string", description="Path prefix to filter by.", required=False),
            ],
            handler=_list_session_files,
        )
    )
    registry.register(
        NativeTool(
            name="edit_file",
            description="Replace an exact string in a SystemVerilog RTL or test file under cores/bench/rtl/ or cores/bench/test/.",
            parameters=[
                ToolParameter(name="path", type="string", description="Workspace-relative file path (e.g. cores/bench/rtl/alu.sv)."),
                ToolParameter(name="old_string", type="string", description="Exact snippet to replace."),
                ToolParameter(name="new_string", type="string", description="Replacement SystemVerilog snippet."),
                ToolParameter(name="replace_all", type="boolean", description="Replace all occurrences if true.", required=False),
            ],
            handler=_edit_session_file,
        )
    )
    return registry


def _fitness_gain_to_objective(log_gain: float) -> float:
    """Map scale-invariant ln(fitness_new / fitness_parent) smoothly into [0.35, 1.0]."""
    frac = max(0.0, min(1.0, (log_gain + 0.20) / 1.70))
    return round(0.35 + 0.65 * frac, 6)


class HweRtlEnvironment(NativeToolUseEnvironment):
    """Multi-turn RV32IM RTL optimization and log-driven repair environment backed by a Halo SandboxExecutor."""

    DEFAULT_MAX_TURNS = 10
    SHAPING_COMPONENTS: tuple[str, ...] = (
        *NativeToolUseEnvironment.SHAPING_COMPONENTS,
        "gate_penalty",
        "accept_margin_bonus",
    )

    HWE_RTL_SYSTEM_PROMPT = (
        "You are an expert RISC-V hardware design and verification agent optimizing an RV32IM CPU "
        "in SystemVerilog (`cores/bench/rtl/*.sv`) for CoreMark iter/sec (Fmax × IPC) on a Tang Nano 20K "
        "FPGA (Gowin GW2A-18C, 20,736 LUT4).\n\n"
        "You have ONLY these 5 tools: `list_files(directory)`, `read_file(path, line_start?, line_end?)`, "
        "`edit_file(path, old_string, new_string)`, `write_file(path, content)`, and `run_bash_command(command)`. "
        "There is no separate `search` tool; use `run_bash_command` (e.g. `grep -rn ...`) for searching.\n"
        "Rules:\n"
        "1. Modify ONLY files under `cores/bench/rtl/` or `cores/bench/test/`.\n"
        "2. Preserve the `core` top module I/O (`io_imem*`, `io_dmem*`, `io_rvfi_*_0`) and RV32IM semantics.\n"
        "3. Always self-check with `verilator --lint-only -Wall` and any available formal/cosim/timing checks "
        "after your last edit, inspect error logs carefully, and fix all issues before finishing."
    )

    def __init__(
        self,
        verification_level: str = "lint",
        harness_root: str | None = None,
        command_timeout: float = 120.0,
        grade_timeout: float = 300.0,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        **kwargs,
    ):
        if verification_level not in VALID_VERIFICATION_LEVELS:
            raise ValueError(
                f"HweRtlEnvironment verification_level must be one of {VALID_VERIFICATION_LEVELS}, got {verification_level!r}"
            )
        require_finite(type(self).__name__, gt=0, command_timeout=command_timeout, grade_timeout=grade_timeout)
        self.verification_level = verification_level
        self.harness_root = harness_root
        self.command_timeout = command_timeout
        self.grade_timeout = grade_timeout
        self.sandbox = sandbox or build_sandbox(backend=sandbox_backend, url=sandbox_url, **(sandbox_options or {}))
        self._owns_sandbox = sandbox is None
        warn_if_unisolated(self.sandbox, type(self).__name__)
        self._sessions: dict[int, SandboxSession] = {}
        self._initial_files: dict[int, dict[str, str]] = {}

        registry = NativeToolRegistry.combine(
            _build_rtl_file_and_edit_tools(),
            build_session_bash_tools(_ACTIVE_RTL_SESSION.get, timeout=command_timeout),
        )
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or self.HWE_RTL_SYSTEM_PROMPT,
            **kwargs,
        )

    def _register_episode(self, episode_id: int, step: EnvStep, context: dict[str, Any]) -> EnvStep:
        out = super()._register_episode(episode_id, step, context)
        self._materialize_workspace(episode_id, context)
        return out

    def _materialize_workspace(self, episode_id: int, context: dict[str, Any]) -> None:
        session = self._sessions.get(episode_id)
        if session is None:
            session = self.sandbox.open_session()
            self._sessions[episode_id] = session

        raw_files = context.get("rtl_files_json") or context.get("rtl_files")
        rtl_files: dict[str, str] = {}
        if isinstance(raw_files, str) and raw_files.strip():
            rtl_files = json.loads(raw_files)
        elif isinstance(raw_files, dict):
            rtl_files = dict(raw_files)

        initial: dict[str, str] = {}
        for rel, content in sorted(rtl_files.items()):
            norm = _normalize_rtl_path(rel)
            session.write_file(norm, content)
            initial[norm] = content
        self._initial_files[episode_id] = initial

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            episode_id = trajectory.info["episode_id"]
            session = self._sessions.get(episode_id)
            if session is None:
                session = self.sandbox.open_session()
                self._sessions[episode_id] = session
            token = _ACTIVE_RTL_SESSION.set(session)
            try:
                yield
            finally:
                _ACTIVE_RTL_SESSION.reset(token)

    def _release_episode(self, episode_id: int) -> None:
        self._initial_files.pop(episode_id, None)
        session = self._sessions.pop(episode_id, None)
        if session is not None:
            session.close()

    def close(self) -> None:
        self._initial_files.clear()
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
        if self._owns_sandbox:
            self.sandbox.close()
        super().close()

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if self.objective_term is None:
            return EpisodeGrade(0.0)
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0, {"gate_penalty": -0.40})

        episode_id = trajectory.info["episode_id"]
        session = self._sessions.get(episode_id)
        initial = self._initial_files.get(episode_id, {})
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        if session is None:
            return self._invalid_grade(trajectory, "missing sandbox session at grading")

        # 1. Sandbox allowlist check and non-trivial RTL modification check
        current_files = session.list_files()
        rtl_changed = False
        for path in current_files:
            norm = _normalize_rtl_path(path)
            if norm.startswith(RTL_ROOT + "/") and norm.endswith((".sv", ".v", ".svh", ".vh")):
                if session.read_file(path) != initial.get(norm):
                    rtl_changed = True
            elif norm not in initial and not _is_allowed_rtl_write(norm):
                if not any(seg in norm.split("/") for seg in ("obj_dir", "sim_build", "__pycache__", ".pytest_cache")):
                    return EpisodeGrade(0.0, {"gate_penalty": -0.50})

        if not rtl_changed:
            return EpisodeGrade(0.0, {"gate_penalty": -0.40})

        # 2. Gate 1: Verilator -Wall lint
        lint_cmd = (
            "set -e\n"
            "PKG=cores/bench/rtl/core_pkg.sv\n"
            "SRCS=$(ls cores/bench/rtl/*.sv | grep -v '/core_pkg\\.sv$' || true)\n"
            "if [ -f \"$PKG\" ]; then FILES=\"$PKG $SRCS\"; else FILES=\"$SRCS\"; fi\n"
            "verilator --lint-only -Wall -Wno-MULTITOP -sv +incdir+cores/bench/rtl $FILES\n"
        )
        lint_res = session.run(lint_cmd, language="bash", timeout=self.command_timeout)
        if lint_res.error is not None:
            return self._invalid_grade(trajectory, f"verilator lint sandbox error: {lint_res.error}")
        if lint_res.timed_out or lint_res.returncode != 0:
            return EpisodeGrade(0.0, {"gate_penalty": -0.35})

        if self.verification_level == "lint":
            return EpisodeGrade(0.60)

        harness = self.harness_root or "/opt/hwe-harness"
        task_mode = ctx.get("task_mode", "optimize")

        # 3. Gate 2: riscv-formal BMC
        if self.verification_level in ("lint_formal", "full"):
            formal_cmd = f"RTL_DIR=$PWD/cores/bench/rtl bash {harness}/formal/run_all.sh"
            formal_res = session.run(formal_cmd, language="bash", timeout=self.grade_timeout)
            if formal_res.error is not None:
                return self._invalid_grade(trajectory, f"formal sandbox error: {formal_res.error}")
            if formal_res.timed_out or formal_res.returncode != 0:
                return EpisodeGrade(0.05, {"gate_penalty": -0.20})
            if self.verification_level == "lint_formal":
                return EpisodeGrade(0.80)

        # 4. Gate 3 & 4: Cycle-accurate cosim + FPGA synthesis/timing
        if self.verification_level in ("lint_cosim", "full"):
            grade_cmd = f"python3 {harness}/scripts/grade_hwe_rtl.py --rtl-dir $PWD/cores/bench/rtl --mode {self.verification_level}"
            grade_res = session.run(grade_cmd, language="bash", timeout=self.grade_timeout)
            if grade_res.error is not None:
                return self._invalid_grade(trajectory, f"cosim/pnr sandbox error: {grade_res.error}")
            out_txt = (grade_res.stdout or "") + "\n" + (grade_res.stderr or "")
            if grade_res.timed_out or grade_res.returncode != 0:
                if "PNR_FAILED" in out_txt:
                    return EpisodeGrade(0.25, {"gate_penalty": -0.05})
                return EpisodeGrade(0.15, {"gate_penalty": -0.10})

            if task_mode == "repair":
                return EpisodeGrade(1.0, {"accept_margin_bonus": 0.15})

            parent_fitness = float(ctx.get("parent_fitness") or 12.12)
            m_fit = _FITNESS_RE.search(out_txt)
            m_lut = _LUT4_RE.search(out_txt)
            if m_fit:
                new_fitness = float(m_fit.group(1))
                lut4 = int(m_lut.group(1)) if m_lut else 0
                if lut4 > GW2A_LUT4_BUDGET:
                    return EpisodeGrade(0.25, {"gate_penalty": -0.05})
                log_gain = math.log(new_fitness / parent_fitness) if (new_fitness > 0 and parent_fitness > 0) else 0.0
                obj = _fitness_gain_to_objective(log_gain)
                shaping = {"accept_margin_bonus": 0.15} if log_gain >= V2_ACCEPT_MARGIN_LN else {}
                return EpisodeGrade(obj, shaping)

            return EpisodeGrade(0.50)

        return EpisodeGrade(0.35)
