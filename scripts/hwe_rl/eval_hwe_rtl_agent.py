#!/usr/bin/env python3
"""Multi-turn EDA Tool-Use Hardware Agent Evaluator & Trajectory Harvester for HWE-RL (ft-nemotron).

Evaluates a base or post-trained model (e.g., Nemotron-3.5-Lightning served via vLLM with
`--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3`)
in an interactive multi-turn hardware engineering loop equipped with sandboxed RTL tools:
  - `read_rtl(path, start_line, end_line)`: inspect exact numbered lines of `rtl/*.sv`
  - `search_rtl(pattern, path)`: search across `rtl/*.sv` for signals, ports, or instantiations
  - `edit_rtl(path, old_text, new_text)`: exact search-and-replace on `rtl/*.sv`
  - `run_verilator()`: run `verilator --lint-only -Wall` on current working RTL
  - `finish(summary)`: finalize candidate RTL

Every final snapshot is deterministically graded against the original held-out parent RTL:
  - Non-trivial RTL code change (ignoring comments & whitespace) strictly inside `rtl/*.sv`
  - Clean `verilator --lint-only -Wall` (0 errors, 0 warnings)

Reproducible single-command eval (runs on 1x B200 in ~12-15 min across 3 seeds x 40 tasks):
    python scripts/hwe_rl/eval_hwe_rtl_agent.py \
        --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
        --base-url http://127.0.0.1:8000/v1 \
        --eval-data env_rl_test.jsonl \
        --seeds 42,43,44 --max-tasks 40 \
        --max-turns 10 --max-tokens 3072 --concurrency 8 \
        --output-json /tmp/eval_agent_3seed.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from eval_hwe_rtl import (
    build_eval_prompt,
    extract_unified_diff,
    verify_candidate_diff,
)

_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_LINT_OFF_RE = re.compile(r"verilator\s+lint_off", re.I)


def _strip_sv_comments(src: str) -> str:
    s = _BLOCK_COMMENT_RE.sub("", src or "")
    s = _LINE_COMMENT_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def added_lint_off_pragma(orig_rtl: dict[str, str], cur_rtl: dict[str, str]) -> bool:
    """Return True if candidate RTL added any new `verilator lint_off` suppression pragma."""
    orig_n = sum(len(_LINT_OFF_RE.findall(v)) for v in orig_rtl.values())
    cur_n = sum(len(_LINT_OFF_RE.findall(v)) for v in cur_rtl.values())
    return cur_n > orig_n

AGENT_SYSTEM_PROMPT = (
    "You are an expert RISC-V hardware designer and Verilator verification engineer working on a 5-stage RV32IM CPU "
    "under `rtl/*.sv`.\n"
    "You have interactive RTL tools: `read_rtl`, `search_rtl`, `edit_rtl`, `run_verilator`, and `finish`.\n"
    "Workflow:\n"
    "1. Use `read_rtl` / `search_rtl` to inspect ONLY the relevant `rtl/*.sv` file(s) and check cross-module ports.\n"
    "2. Make a minimal, surgical RTL change using `edit_rtl` (exact verbatim `old_text` copied from `read_rtl`). "
    "Preserve the `core` top-level module I/O and all RVFI retirement contracts.\n"
    "3. ALWAYS call `run_verilator()` after editing. If Verilator reports ANY `%Error` or `%Warning` (e.g., "
    "`WIDTHEXPAND`, `WIDTHTRUNC`, `PINMISSING`, `ALWCOMBORDER`, `UNUSEDSIGNAL`, `UNOPTFLAT`), fix it immediately "
    "with `edit_rtl` and re-run `run_verilator()` until it returns `PASS`.\n"
    "4. Once `run_verilator()` returns `PASS` with a real non-trivial RTL change, call `finish(summary)`.\n"
    "Keep reasoning concise and focused; do NOT make comment-only edits."
)

RTL_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_rtl",
            "description": "Read numbered lines from a SystemVerilog file under rtl/*.sv.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path under rtl/, e.g. 'rtl/alu.sv'."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 220)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_rtl",
            "description": "Search for a signal, port, or regex pattern across rtl/*.sv (or one file).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Substring or regex to search for."},
                    "path": {"type": "string", "description": "Optional single file under rtl/ to search."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_rtl",
            "description": "Replace an exact unique block of text in a file under rtl/*.sv.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path under rtl/, e.g. 'rtl/alu.sv'."},
                    "old_text": {"type": "string", "description": "Exact verbatim existing lines copied from read_rtl (without line numbers)."},
                    "new_text": {"type": "string", "description": "Replacement SystemVerilog lines."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_verilator",
            "description": "Run `verilator --lint-only -Wall` on the current rtl/*.sv workspace and return exact diagnostics.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish the task once your RTL edit passes run_verilator().",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief 1-2 sentence summary of the verified RTL change."},
                },
                "required": ["summary"],
            },
        },
    },
]

_TMP_PATH_RE = re.compile(r"/[^\s:]+/(rtl/\S+)")


def _sanitize_rtl_path(path: str) -> str | None:
    p = (path or "").strip().lstrip("./")
    if p.startswith("cores/bench/rtl/"):
        p = "rtl/" + p[len("cores/bench/rtl/") :]
    if not p.startswith("rtl/") and "/" not in p and p.endswith(".sv"):
        p = "rtl/" + p
    if not p.startswith("rtl/") or ".." in p.split("/") or not p.endswith(".sv"):
        return None
    return p


def run_verilator_on_dict(rtl_files: dict[str, str], timeout: float = 30.0) -> tuple[bool, str]:
    """Run `verilator --lint-only -Wall` on an in-memory `rtl/*.sv` map; return (passed, clean_output)."""
    verilator_bin = shutil.which("verilator")
    if not verilator_bin:
        return False, "ERROR: verilator binary not found in PATH"
    with tempfile.TemporaryDirectory(prefix="hwe_agent_lint_") as td:
        root = Path(td)
        sv_paths: list[str] = []
        for rel, body in sorted(rtl_files.items()):
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")
            if rel.endswith(".sv"):
                sv_paths.append(str(fp))
        # Ensure core_pkg.sv is parsed first if present
        sv_paths.sort(key=lambda s: (0 if s.endswith("core_pkg.sv") else 1, s))
        cmd = [
            verilator_bin,
            "--lint-only",
            "-Wall",
            "--top-module",
            "core",
            f"-I{root / 'rtl'}",
            *sv_paths,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "ERROR: verilator timed out"
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        out = _TMP_PATH_RE.sub(r"\1", out)
        if proc.returncode == 0:
            return True, "PASS: Verilator --lint-only -Wall clean (0 errors, 0 warnings)."
        return False, out[:2400]


def has_nontrivial_rtl_change(orig_rtl: dict[str, str], cur_rtl: dict[str, str]) -> bool:
    for fn in set(orig_rtl) | set(cur_rtl):
        if _strip_sv_comments(orig_rtl.get(fn, "")) != _strip_sv_comments(cur_rtl.get(fn, "")):
            return True
    return False


def build_unified_diff(orig_rtl: dict[str, str], cur_rtl: dict[str, str]) -> str:
    chunks: list[str] = []
    for fn in sorted(set(orig_rtl) | set(cur_rtl)):
        a = orig_rtl.get(fn, "")
        b = cur_rtl.get(fn, "")
        if a == b:
            continue
        diff_lines = list(
            difflib.unified_diff(
                a.splitlines(keepends=True),
                b.splitlines(keepends=True),
                fromfile=f"a/{fn}",
                tofile=f"b/{fn}",
                n=3,
            )
        )
        if diff_lines:
            chunks.append(f"diff --git a/{fn} b/{fn}\n" + "".join(diff_lines))
    return "".join(chunks)


def build_agent_initial_messages(task: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build compact tool-use prompt (task spec + file manifest, NOT 35k-token full RTL dump)."""
    rtl_files: dict[str, str] = json.loads(task["rtl_files_json"])
    base_msgs = build_eval_prompt(task)
    full_user = base_msgs[-1]["content"]
    # Keep task description / failure diagnostics before the giant RTL file dump
    m = re.search(r"^=== rtl/", full_user, re.M)
    header = full_user[: m.start()].strip() if m else full_user[:4000].strip()
    manifest_lines = [f"- `{fn}` ({len(body.splitlines())} lines)" for fn, body in sorted(rtl_files.items())]
    user_msg = (
        f"{header}\n\n"
        "### Available RTL Files (`rtl/*.sv`)\n"
        + "\n".join(manifest_lines)
        + "\n\nUse `read_rtl` / `search_rtl` to inspect the relevant file(s), apply a clean surgical edit with "
        "`edit_rtl`, verify with `run_verilator()` until it returns PASS, then call `finish`."
    )
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ], rtl_files


def call_chat_with_tools(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout: float,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'EMPTY'}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def _exec_tool(
    name: str,
    args: dict[str, Any],
    cur_rtl: dict[str, str],
    orig_rtl: dict[str, str],
) -> tuple[str, dict[str, Any]]:
    meta: dict[str, Any] = {"done": False, "verilator_ran": False, "verilator_passed": False, "edited": False}
    if name == "read_rtl":
        p = _sanitize_rtl_path(str(args.get("path", "")))
        if not p or p not in cur_rtl:
            return f"ERROR: file not found: {args.get('path')!r}. Available: {sorted(cur_rtl.keys())}", meta
        lines = cur_rtl[p].splitlines()
        s = max(1, int(args.get("start_line") or 1))
        e = min(len(lines), int(args.get("end_line") or (s + 219)))
        if e - s > 260:
            e = s + 260
        numbered = [f"{i + 1:4d}: {lines[i]}" for i in range(s - 1, e)]
        hdr = f"=== {p} (lines {s}-{e} of {len(lines)}) ==="
        return hdr + "\n" + "\n".join(numbered), meta

    if name == "search_rtl":
        pat = str(args.get("pattern") or "")
        if not pat:
            return "ERROR: empty pattern", meta
        target_p = args.get("path")
        files = [(_sanitize_rtl_path(str(target_p)) or "")] if target_p else sorted(cur_rtl.keys())
        hits: list[str] = []
        try:
            rx = re.compile(pat)
        except re.error:
            rx = re.compile(re.escape(pat))
        for fn in files:
            if fn not in cur_rtl:
                continue
            for idx, ln in enumerate(cur_rtl[fn].splitlines(), 1):
                if rx.search(ln):
                    hits.append(f"{fn}:{idx}: {ln}")
                    if len(hits) >= 40:
                        break
            if len(hits) >= 40:
                break
        return ("\n".join(hits) if hits else f"No matches for {pat!r}."), meta

    if name == "edit_rtl":
        p = _sanitize_rtl_path(str(args.get("path", "")))
        if not p:
            return f"ERROR: invalid path {args.get('path')!r} (must be rtl/*.sv)", meta
        old_t = str(args.get("old_text") or "")
        new_t = str(args.get("new_text") or "")
        if p not in cur_rtl:
            if not old_t:
                cur_rtl[p] = new_t if new_t.endswith("\n") else new_t + "\n"
                meta["edited"] = True
                return f"OK: created new file {p} ({len(cur_rtl[p].splitlines())} lines).", meta
            return f"ERROR: file {p} does not exist. Available: {sorted(cur_rtl.keys())}", meta
        body = cur_rtl[p]
        if not old_t:
            return "ERROR: old_text must be non-empty for existing files. Use read_rtl first.", meta
        cnt = body.count(old_t)
        if cnt == 0:
            # Try stripping leading line numbers if the model accidentally copied "  42: " prefixes
            stripped_old = re.sub(r"^\s*\d+:\s?", "", old_t, flags=re.M)
            if stripped_old != old_t and body.count(stripped_old) == 1:
                old_t = stripped_old
                cnt = 1
        if cnt == 0:
            first_tok = next((ln.strip() for ln in old_t.splitlines() if ln.strip()), "")
            hint = ""
            if first_tok:
                near = [f"line {i+1}: {l}" for i, l in enumerate(body.splitlines()) if first_tok[:30] in l][:4]
                if near:
                    hint = " Closest lines:\n" + "\n".join(near)
            return f"ERROR: old_text not found verbatim in {p}. Call read_rtl({p!r}) and copy exact lines without line numbers.{hint}", meta
        if cnt > 1:
            return f"ERROR: old_text matched {cnt} times in {p}. Include 2-3 more surrounding lines to make it unique.", meta
        if _LINT_OFF_RE.search(new_t) and len(_LINT_OFF_RE.findall(new_t)) > len(_LINT_OFF_RE.findall(old_t)):
            return "ERROR: adding `verilator lint_off` pragmas is forbidden. Fix the actual RTL width/signal/port cleanly.", meta
        cur_rtl[p] = body.replace(old_t, new_t, 1)
        if not cur_rtl[p].endswith("\n"):
            cur_rtl[p] += "\n"
        meta["edited"] = True
        return f"OK: updated {p} ({len(old_t.splitlines())} -> {len(new_t.splitlines())} lines). Run run_verilator() next.", meta

    if name == "run_verilator":
        ok, out = run_verilator_on_dict(cur_rtl)
        meta["verilator_ran"] = True
        meta["verilator_passed"] = ok
        if ok and not has_nontrivial_rtl_change(orig_rtl, cur_rtl):
            return out + "\nNOTE: No non-trivial RTL code change detected yet relative to original files.", meta
        return out, meta

    if name == "finish":
        meta["done"] = True
        return f"Finished: {str(args.get('summary') or '').strip()[:300]}", meta

    return f"ERROR: unknown tool {name!r}", meta


def run_agent_episode(
    task: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    temperature: float,
    max_turns: int,
    max_tokens: int,
    timeout: float,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    messages, orig_rtl = build_agent_initial_messages(task)
    cur_rtl = dict(orig_rtl)

    total_completion_tokens = 0
    total_tool_calls = 0
    turns = 0
    verilator_calls = 0
    verilator_first_pass = False
    verilator_ever_failed = False
    truncated_turns = 0
    api_error = ""

    for turn in range(max_turns):
        turns = turn + 1
        try:
            resp = call_chat_with_tools(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                tools=RTL_AGENT_TOOLS,
                seed=seed + turn * 17,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                disable_thinking=disable_thinking,
            )
        except Exception as exc:
            api_error = f"{type(exc).__name__}: {exc}"
            break

        total_completion_tokens += resp["completion_tokens"]
        if resp["finish_reason"] == "length":
            truncated_turns += 1

        asst_msg: dict[str, Any] = {"role": "assistant", "content": resp["content"]}
        if resp["reasoning"]:
            asst_msg["reasoning_content"] = resp["reasoning"]

        tcs = resp["tool_calls"]
        if tcs:
            # Normalize wire-form tool_calls (clean JSON string arguments)
            norm_tcs = []
            for idx, tc in enumerate(tcs):
                fn = (tc.get("function") or {})
                fn_name = fn.get("name") or ""
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    arg_dict = raw_args
                    arg_str = json.dumps(raw_args, ensure_ascii=False)
                else:
                    try:
                        arg_dict = json.loads(raw_args or "{}")
                        if not isinstance(arg_dict, dict):
                            arg_dict = {}
                    except Exception:
                        arg_dict = {}
                    arg_str = json.dumps(arg_dict, ensure_ascii=False)
                tc_id = tc.get("id") or f"call_{turn}_{idx}"
                norm_tcs.append({"id": tc_id, "type": "function", "function": {"name": fn_name, "arguments": arg_str}})
            asst_msg["tool_calls"] = norm_tcs
            messages.append(asst_msg)

            stop_episode = False
            for tc in norm_tcs:
                total_tool_calls += 1
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"]["arguments"])
                tool_out, meta = _exec_tool(fn_name, fn_args, cur_rtl, orig_rtl)
                if meta["verilator_ran"]:
                    verilator_calls += 1
                    if meta["verilator_passed"]:
                        if verilator_calls == 1:
                            verilator_first_pass = True
                    else:
                        verilator_ever_failed = True
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": tool_out,
                    }
                )
                if meta["done"]:
                    stop_episode = True
            if stop_episode:
                break
        else:
            messages.append(asst_msg)
            # Fallback: if model emitted a unified diff in text, test applying it
            diff_txt = extract_unified_diff(resp["content"])
            if diff_txt:
                ver = verify_candidate_diff(cur_rtl, diff_txt, None, False, False)
                if ver["diff_applies"] and ver["rtl_changed"]:
                    # Apply into cur_rtl via temp git apply
                    with tempfile.TemporaryDirectory(prefix="hwe_fb_") as td:
                        root = Path(td)
                        for rel, body in cur_rtl.items():
                            fp = root / rel
                            fp.parent.mkdir(parents=True, exist_ok=True)
                            fp.write_text(body, encoding="utf-8")
                        p_file = root / "cand.patch"
                        p_file.write_text(diff_txt, encoding="utf-8")
                        ap = subprocess.run(["git", "apply", str(p_file)], cwd=root, capture_output=True)
                        if ap.returncode == 0:
                            for rel in list(cur_rtl.keys()):
                                fp = root / rel
                                if fp.exists():
                                    cur_rtl[rel] = fp.read_text(encoding="utf-8")
                if ver["lint_passed"]:
                    break
                if turn + 1 < max_turns:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Please use `edit_rtl` and `run_verilator()` tools directly. Status: {(ver.get('error') or 'no edit applied')[:600]}",
                        }
                    )
                    continue
            break

    rtl_changed = has_nontrivial_rtl_change(orig_rtl, cur_rtl)
    pragma_hack = added_lint_off_pragma(orig_rtl, cur_rtl)
    lint_passed = False
    lint_err = ""
    if pragma_hack:
        rtl_changed = False
        lint_err = "forbidden_verilator_lint_off_pragma"
    elif rtl_changed:
        lint_passed, lint_out = run_verilator_on_dict(cur_rtl)
        if not lint_passed:
            lint_err = lint_out[:800]
    else:
        lint_err = "no_rtl_change"

    diff_final = build_unified_diff(orig_rtl, cur_rtl) if rtl_changed else ""
    score = (0.10 if rtl_changed else 0.0) + (0.40 if (rtl_changed and lint_passed) else 0.0)
    # Dense RLVR reward in [0, 1]
    if rtl_changed and lint_passed:
        reward = 1.0
    elif rtl_changed:
        warnings_only = "%Warning" in lint_err and "%Error" not in lint_err
        reward = 0.25 if warnings_only else 0.15
    else:
        reward = 0.0

    return {
        "task_id": task["task_id"],
        "task_mode": task.get("task_mode", "optimize"),
        "seed": seed,
        "turns": turns,
        "tool_calls": total_tool_calls,
        "verilator_calls": verilator_calls,
        "verilator_first_pass": bool(rtl_changed and lint_passed and verilator_first_pass),
        "verilator_repaired": bool(rtl_changed and lint_passed and verilator_ever_failed),
        "truncated_turns": truncated_turns,
        "completion_tokens": total_completion_tokens,
        "rtl_changed": rtl_changed,
        "lint_passed": lint_passed,
        "score": round(score, 4),
        "reward": reward,
        "error": api_error or lint_err,
        "diff": diff_final,
        "messages": messages,
    }


def _resolve_eval_data_text(spec: str) -> str:
    """Read eval JSONL from a local path or `hf://<owner>/<repo>/<filename>`."""
    if spec.startswith("hf://"):
        parts = spec[len("hf://") :].split("/", 2)
        if len(parts) != 3:
            raise ValueError(f"Expected hf://<owner>/<repo>/<filename>, got {spec!r}")
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = parts[2]
        try:
            from huggingface_hub import hf_hub_download  # type: ignore

            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                token=os.environ.get("HF_TOKEN") or None,
            )
            return Path(local_path).read_text(encoding="utf-8")
        except Exception:
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
            headers = {"User-Agent": "halo-hwe-rl-eval/1.0"}
            tok = os.environ.get("HF_TOKEN")
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read().decode("utf-8")
    return Path(spec).read_text(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-turn Verilator Tool-Use Hardware Agent Evaluator.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--api-key-env", default="EVAL_API_KEY")
    ap.add_argument(
        "--eval-data",
        default="hf://scarionn/hwe-rl-halo-eval/env_rl_test.jsonl",
        help="Path to local JSONL or hf://<repo_id>/<filename> (default: hf://scarionn/hwe-rl-halo-eval/env_rl_test.jsonl).",
    )
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--max-tasks", type=int, default=40)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--save-trajectories", type=Path, default=None, help="Optional JSONL path to save full multi-turn trajectories.")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    raw_tasks = [json.loads(ln) for ln in _resolve_eval_data_text(args.eval_data).splitlines() if ln.strip()]
    repairs = [t for t in raw_tasks if t.get("task_mode") == "repair"]
    opts = [t for t in raw_tasks if t.get("task_mode") != "repair"]
    if args.max_tasks > 0 and args.max_tasks < len(raw_tasks):
        n_rep = min(len(repairs), max(1, round(args.max_tasks * 0.25)))
        tasks = repairs[:n_rep] + opts[: args.max_tasks - n_rep]
    else:
        tasks = repairs + opts

    print(
        f"[eval_agent] model={args.model} tasks={len(tasks)} (repair={sum(t.get('task_mode')=='repair' for t in tasks)}) "
        f"seeds={seeds} max_turns={args.max_turns} max_tokens={args.max_tokens} temp={args.temperature}",
        flush=True,
    )

    tools_json_str = json.dumps(RTL_AGENT_TOOLS, ensure_ascii=False)
    all_records: list[dict[str, Any]] = []
    per_seed: list[dict[str, Any]] = []

    traj_fh = None
    if args.save_trajectories is not None:
        args.save_trajectories.parent.mkdir(parents=True, exist_ok=True)
        traj_fh = args.save_trajectories.open("w", encoding="utf-8")

    try:
        for seed in seeds:
            seed_recs: list[dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [
                    ex.submit(
                        run_agent_episode,
                        t,
                        base_url=args.base_url,
                        api_key=api_key,
                        model=args.model,
                        seed=seed,
                        temperature=args.temperature,
                        max_turns=args.max_turns,
                        max_tokens=args.max_tokens,
                        timeout=args.timeout,
                        disable_thinking=args.disable_thinking,
                    )
                    for t in tasks
                ]
                for fut in concurrent.futures.as_completed(futs):
                    r = fut.result()
                    seed_recs.append(r)
                    if traj_fh is not None:
                        traj_fh.write(
                            json.dumps(
                                {
                                    "task_id": r["task_id"],
                                    "task_mode": r["task_mode"],
                                    "seed": r["seed"],
                                    "tools": tools_json_str,
                                    "messages": r["messages"],
                                    "rtl_changed": r["rtl_changed"],
                                    "lint_passed": r["lint_passed"],
                                    "reward": r["reward"],
                                    "turns": r["turns"],
                                    "tool_calls": r["tool_calls"],
                                    "diff": r["diff"],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            if traj_fh is not None:
                traj_fh.flush()

            n = max(1, len(seed_recs))
            s_summary = {
                "seed": seed,
                "n_tasks": len(seed_recs),
                "edit_applied_rate": round(sum(r["rtl_changed"] for r in seed_recs) / n, 4),
                "verilator_pass_rate": round(sum(r["rtl_changed"] and r["lint_passed"] for r in seed_recs) / n, 4),
                "verilator_first_pass_rate": round(sum(r["verilator_first_pass"] for r in seed_recs) / n, 4),
                "verilator_repaired_rate": round(sum(r["verilator_repaired"] for r in seed_recs) / n, 4),
                "mean_turns": round(statistics.fmean(r["turns"] for r in seed_recs), 2),
                "mean_tool_calls": round(statistics.fmean(r["tool_calls"] for r in seed_recs), 2),
                "mean_completion_tokens": round(statistics.fmean(r["completion_tokens"] for r in seed_recs), 1),
                "mean_score": round(statistics.fmean(r["score"] for r in seed_recs), 4),
            }
            per_seed.append(s_summary)
            print(f"  seed={seed}: {json.dumps(s_summary)}", flush=True)
            for r in seed_recs:
                slim = {k: v for k, v in r.items() if k not in ("messages", "diff")}
                slim["diff_chars"] = len(r["diff"])
                all_records.append(slim)
    finally:
        if traj_fh is not None:
            traj_fh.close()

    by_mode: dict[str, Any] = {}
    for mode in ("repair", "optimize"):
        sub = [r for r in all_records if r["task_mode"] == mode]
        if sub:
            by_mode[mode] = {
                "n_evals": len(sub),
                "edit_applied_rate": round(sum(r["rtl_changed"] for r in sub) / len(sub), 4),
                "verilator_pass_rate": round(sum(r["rtl_changed"] and r["lint_passed"] for r in sub) / len(sub), 4),
                "mean_score": round(statistics.fmean(r["score"] for r in sub), 4),
            }

    agg = {
        "model": args.model,
        "mode": "multi_turn_verilator_agent",
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "n_tasks": len(tasks),
        "repeats": len(seeds),
        "mean_edit_applied_rate": round(statistics.fmean(s["edit_applied_rate"] for s in per_seed), 4),
        "mean_verilator_pass_rate": round(statistics.fmean(s["verilator_pass_rate"] for s in per_seed), 4),
        "mean_verilator_first_pass_rate": round(statistics.fmean(s["verilator_first_pass_rate"] for s in per_seed), 4),
        "mean_verilator_repaired_rate": round(statistics.fmean(s["verilator_repaired_rate"] for s in per_seed), 4),
        "mean_turns": round(statistics.fmean(s["mean_turns"] for s in per_seed), 2),
        "mean_tool_calls": round(statistics.fmean(s["mean_tool_calls"] for s in per_seed), 2),
        "mean_completion_tokens": round(statistics.fmean(s["mean_completion_tokens"] for s in per_seed), 1),
        "mean_score": round(statistics.fmean(s["mean_score"] for s in per_seed), 4),
        "by_mode": by_mode,
        "per_seed": per_seed,
        "records": all_records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    print("\n[eval_agent] AGGREGATE:", json.dumps({k: v for k, v in agg.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
