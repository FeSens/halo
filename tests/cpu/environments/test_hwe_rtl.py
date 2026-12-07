"""CPU unit tests for HweRtlEnvironment: workspace materialization, allowlist guards, infra faults, and grading."""

import json
from dataclasses import dataclass

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, EPISODE_INVALID_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.coding.hwe_rtl import (
    _ACTIVE_RTL_SESSION,
    HweRtlEnvironment,
    _edit_session_file,
    _fitness_gain_to_objective,
    _read_session_file,
)


@dataclass
class FakeSandboxSession(SandboxSession):
    lint_rc: int = 0
    lint_error: str | None = None

    def __post_init__(self) -> None:
        self.files: dict[str, str] = {}
        self.commands: list[str] = []

    def run(
        self, code: str, *, stdin: str = "", timeout: float = 15.0, language: str = "python", files=None
    ) -> SandboxResult:
        self.commands.append(code)
        if self.lint_error is not None:
            return SandboxResult(error=self.lint_error)
        return SandboxResult(stdout="", stderr="lint error" if self.lint_rc else "", returncode=self.lint_rc)

    def write_file(self, path: str, content: str) -> None:
        self.files[path] = content

    def read_file(self, path: str) -> str | None:
        return self.files.get(path)

    def list_files(self) -> list[str]:
        return sorted(self.files)


class FakeSandboxExecutor(SandboxExecutor):
    isolated = True

    def __init__(self, lint_rc: int = 0, lint_error: str | None = None) -> None:
        self.lint_rc = lint_rc
        self.lint_error = lint_error
        self.sessions: list[FakeSandboxSession] = []

    def open_session(self) -> SandboxSession:
        sess = FakeSandboxSession(lint_rc=self.lint_rc, lint_error=self.lint_error)
        self.sessions.append(sess)
        return sess


def test_hwe_rtl_materializes_edits_and_grades_lint() -> None:
    executor = FakeSandboxExecutor(lint_rc=0)
    env = HweRtlEnvironment(verification_level="lint", sandbox=executor)
    assert "tool_shaping" in env.SHAPING_COMPONENTS
    assert "gate_penalty" in env.SHAPING_COMPONENTS
    assert not env.requires_answer

    ctx = {"rtl_files_json": json.dumps({"rtl/alu.sv": "module alu; endmodule\n"})}
    ep_ids, _ = env.reset(["Optimize alu.sv"], contexts=[ctx])
    ep_id = ep_ids[0]
    session = env._sessions[ep_id]

    assert session.read_file("cores/bench/rtl/alu.sv") == "module alu; endmodule\n"

    traj = Trajectory(info={"episode_id": ep_id, COMPLETED_KEY: True, CONTEXT_KEY: ctx})
    noop = env._grade_episode(traj, ctx)
    assert noop.objective == 0.0 and noop.shaping["gate_penalty"] == -0.40

    tok = _ACTIVE_RTL_SESSION.set(session)
    try:
        res = _edit_session_file("rtl/alu.sv", "module alu; endmodule", "module alu; logic x; endmodule")
        assert res.startswith("ok:")
        sliced = _read_session_file("rtl/alu.sv", line_start=1, line_end=1)
        assert sliced == "1: module alu; logic x; endmodule"
        bad = _edit_session_file("tools/orchestrator.py", "a", "b")
        assert bad.startswith("error:")
        esc = _edit_session_file("cores/bench/rtl/../../etc/passwd", "a", "b")
        assert esc.startswith("error:")
    finally:
        _ACTIVE_RTL_SESSION.reset(tok)

    grade_ok = env._grade_episode(traj, ctx)
    assert grade_ok.objective == 0.60

    session.write_file("tools/hack.py", "print(1)")
    viol = env._grade_episode(traj, ctx)
    assert viol.objective == 0.0 and viol.shaping["gate_penalty"] == -0.50
    env.close()


def test_hwe_rtl_penalizes_lint_failure_voids_infra_fault_and_scales_fitness() -> None:
    executor = FakeSandboxExecutor(lint_rc=1)
    env = HweRtlEnvironment(verification_level="lint", sandbox=executor)
    ctx = {"rtl_files_json": json.dumps({"rtl/alu.sv": "module alu; endmodule\n"})}
    ep_ids, _ = env.reset(["Optimize alu.sv"], contexts=[ctx])
    ep_id = ep_ids[0]
    env._sessions[ep_id].write_file("cores/bench/rtl/alu.sv", "module alu; broken")
    traj = Trajectory(info={"episode_id": ep_id, COMPLETED_KEY: True, CONTEXT_KEY: ctx})
    grade_bad = env._grade_episode(traj, ctx)
    assert grade_bad.objective == 0.0 and grade_bad.shaping["gate_penalty"] == -0.35
    assert _fitness_gain_to_objective(0.0) < _fitness_gain_to_objective(0.5) < _fitness_gain_to_objective(1.5) <= 1.0
    env.close()

    infra_env = HweRtlEnvironment(verification_level="lint", sandbox=FakeSandboxExecutor(lint_error="verilator missing"))
    ep_ids2, _ = infra_env.reset(["Optimize alu.sv"], contexts=[ctx])
    ep_id2 = ep_ids2[0]
    infra_env._sessions[ep_id2].write_file("cores/bench/rtl/alu.sv", "module alu; logic y; endmodule\n")
    traj2 = Trajectory(info={"episode_id": ep_id2, COMPLETED_KEY: True, CONTEXT_KEY: ctx})
    grade_infra = infra_env._grade_episode(traj2, ctx)
    assert grade_infra.objective == 0.0
    assert traj2.info.get(EPISODE_INVALID_KEY) is True
    infra_env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
