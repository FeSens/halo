#!/usr/bin/env python3
"""Launch Halo 1.3.0 Blackwell training stages and vLLM+Verilator 3-seed eval on Modal B200.

Runs official Halo trainers (`scripts/training/sft.py`, `scripts/training/preference/dpo.py`,
`scripts/training/grpo/offline.py`) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on
Modal `B200:8` with checkpoints persisted to a Modal v2 Volume (`halo-runs`) and optionally pushed
to a PRIVATE HuggingFace model repo (`private=True`).

Examples:
    # 1. 5-step smoke test on B200:8 (~4 min, ~$3)
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/hwe_rl/run_modal.py --stage sft --smoke

    # 2. Full Stage 1 SFT on B200:8 (~35 min, ~$24-$34) + push to private HF repo
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/hwe_rl/run_modal.py \
        --stage sft --push-repo scarionn/hwe-rl-gptoss20b-sft

    # 3. Stage 2 DPO (code gold) starting from Stage 1 checkpoint on the Modal Volume
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/hwe_rl/run_modal.py \
        --stage dpo-gold --model-path /mnt/halo/checkpoints/stage1-sft \
        --push-repo scarionn/hwe-rl-gptoss20b-dpo-gold

    # 4. Official 3-seed Verilator eval on 1x B200 (~12 min, ~$1.50)
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/hwe_rl/run_modal.py::eval_main \
        --model-path /mnt/halo/checkpoints/stage1-sft --out-name eval_stage1_sft_3seed.json
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[2] if len(_PARENTS) > 2 else Path("/workspace")
HWE_SCRIPTS_DIR = REPO_ROOT / "scripts" / "hwe_rl"
JINJA_DIR = REPO_ROOT / "jinja-templates" / "gpt-oss"

STAGE_SPECS = {
    "sft": (
        "scripts/training/sft.py",
        "scripts/hwe_rl/configs/stage1_sft_gptoss20b_b200_ep8.yaml",
        "stage1-sft",
        [],
    ),
    "dpo": (
        "scripts/training/preference/dpo.py",
        "scripts/hwe_rl/configs/stage2_dpo_gptoss20b_b200_ep8.yaml",
        "stage2-dpo",
        [],
    ),
    "dpo-gold": (
        "scripts/training/preference/dpo.py",
        "scripts/hwe_rl/configs/stage2_dpo_gptoss20b_b200_ep8.yaml",
        "stage2-dpo-gold",
        ["--dataset=scarionn/hwe-rl-halo-dpo-code-gold"],
    ),
    "offline-grpo": (
        "scripts/training/grpo/offline.py",
        "scripts/hwe_rl/configs/stage2b_offline_grpo_gptoss20b_b200_ep8.yaml",
        "stage2b-offline-grpo",
        [],
    ),
    "nemotron-sft": (
        "scripts/training/sft.py",
        "scripts/hwe_rl/configs/nemotron_stage1_sft_b200_ep8_lora.yaml",
        "nemotron-stage1-sft",
        [],
    ),
    "nemotron-surgical-sft": (
        "scripts/training/sft.py",
        "scripts/hwe_rl/configs/nemotron_stage1b_surgical_sft_b200_lora.yaml",
        "nemotron-stage1b-surgical-sft",
        ["--gradient_accumulation_steps=4"],
    ),
    "nemotron-surgical-think-sft": (
        "scripts/training/sft.py",
        "scripts/hwe_rl/configs/nemotron_stage1b_surgical_think_sft_b200_lora.yaml",
        "nemotron-stage1b-surgical-think-sft",
        ["--gradient_accumulation_steps=2"],
    ),
    "nemotron-smpo": (
        "scripts/training/preference/smpo.py",
        "scripts/hwe_rl/configs/nemotron_stage2_smpo_b200_ep8_lora.yaml",
        "nemotron-stage2-smpo",
        [],
    ),
    "nemotron-offline-grpo": (
        "scripts/training/grpo/offline.py",
        "scripts/hwe_rl/configs/nemotron_stage2b_offline_grpo_b200_ep8_lora.yaml",
        "nemotron-stage2b-offline-grpo",
        [],
    ),
    "nemotron-onpolicy-grpo": (
        "scripts/training/grpo/offline.py",
        "scripts/hwe_rl/configs/nemotron_stage2b_onpolicy_grpo_b200_lora.yaml",
        "nemotron-stage2b-think-onpolicy-grpo",
        [],
    ),
    "nemotron-iter2-verilator-grpo": (
        "scripts/training/grpo/offline.py",
        "scripts/hwe_rl/configs/nemotron_stage2b_iter2_verilator_grpo_b200_lora.yaml",
        "nemotron-stage2b-iter2-verilator-grpo",
        [],
    ),
    "nemotron-tool-rft": (
        "scripts/training/sft.py",
        "scripts/hwe_rl/configs/nemotron_stage3_tool_rft_b200_lora.yaml",
        "nemotron-stage3-tool-rft",
        ["--gradient_accumulation_steps=1"],
    ),
    "nemotron-tool-grpo": (
        "scripts/training/grpo/offline.py",
        "scripts/hwe_rl/configs/nemotron_stage3b_tool_grpo_b200_lora.yaml",
        "nemotron-stage3b-tool-grpo",
        [],
    ),
    "nemotron-tool-rft-v2": (
        "scripts/training/sft.py",
        "scripts/hwe_rl/configs/nemotron_stage4_tool_rft_v2_b200_lora.yaml",
        "nemotron-stage4-tool-rft-v2",
        ["--gradient_accumulation_steps=1"],
    ),
}

app = modal.App("halo-hwe-rl")


def _resolve_ckpt_dir(model_path: str) -> str:
    """If model_path is a local run dir holding checkpoint-<N> subdirs without a root config.json, return the latest."""
    if not model_path:
        return model_path
    p = Path(model_path)
    if p.is_dir() and not (p / "config.json").exists():
        ckpts = sorted(
            (c for c in p.glob("checkpoint-*") if c.is_dir() and c.name.split("-")[-1].isdigit()),
            key=lambda c: int(c.name.split("-")[-1]),
        )
        if ckpts:
            return str(ckpts[-1])
    return model_path

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "TRITON_CACHE_DIR": "/mnt/halo/triton_cache",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(HWE_SCRIPTS_DIR), remote_path="/workspace/scripts/hwe_rl")
)

eval_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "apt-get update -qq && apt-get install -y -qq verilator git python-is-python3 && rm -rf /var/lib/apt/lists/*",
        "ln -sf $(command -v python3) /usr/local/bin/python && python --version",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' huggingface_hub",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(str(HWE_SCRIPTS_DIR), remote_path="/workspace/scripts/hwe_rl")
    .add_local_dir(str(JINJA_DIR), remote_path="/workspace/jinja-templates/gpt-oss")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run_stage_impl(
    stage: str = "sft",
    smoke: bool = False,
    model_path: str = "",
    output_name: str = "",
    push_repo: str = "",
    extra_args: list[str] | None = None,
    nproc: int = 8,
) -> dict:
    if stage not in STAGE_SPECS:
        raise ValueError(f"Unknown stage {stage!r}; choose from {sorted(STAGE_SPECS)}")

    volume.reload()
    resolved_model_path = _resolve_ckpt_dir(model_path)

    script_rel, cfg_rel, default_name, stage_extra = STAGE_SPECS[stage]
    run_name = output_name or (f"smoke-{default_name}" if smoke else default_name)
    out_dir = Path("/mnt/halo/checkpoints") / run_name

    for d in ("hf", "hf/datasets", "tmp", "triton_cache", "checkpoints", "evals"):
        (Path("/mnt/halo") / d).mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=False)

    cmd = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        script_rel,
        cfg_rel,
        f"--output_dir={out_dir}",
        "--report_to=none",
    ]
    if nproc != 8:
        # Keep effective batch size constant (32 packed seqs/step) across 8/4/2 GPUs unless stage_extra overrides
        cmd.append(f"--expert_parallel_size={nproc}")
        if not any(a.startswith("--gradient_accumulation_steps") for a in stage_extra):
            ga = max(1, 32 // nproc)
            cmd.append(f"--gradient_accumulation_steps={ga}")
    cmd.extend(stage_extra)
    if resolved_model_path:
        cmd.append(f"--model_name_or_path={resolved_model_path}")
    if smoke:
        cmd.extend([
            "--max_steps=5",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--warmup_steps=1",
        ])
    if extra_args:
        cmd.extend(extra_args)

    print(f"[run_modal] Launching stage={stage} nproc={nproc} smoke={smoke}:", " ".join(cmd), flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd="/workspace")
    elapsed_s = round(time.monotonic() - t0, 1)
    volume.commit()

    if proc.returncode != 0:
        raise RuntimeError(f"Halo stage={stage} exited with code {proc.returncode} after {elapsed_s}s")

    ckpts = sorted(
        (p for p in out_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    final_ckpt = ckpts[-1] if ckpts else out_dir
    files = sorted(p.name for p in final_ckpt.iterdir()) if final_ckpt.exists() else []
    print(
        f"[run_modal] Completed stage={stage} in {elapsed_s}s; final_ckpt={final_ckpt} "
        f"({len(files)} files): {files[:15]}",
        flush=True,
    )

    pushed_url = ""
    if push_repo and not smoke:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=push_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(final_ckpt),
            repo_id=push_repo,
            repo_type="model",
            ignore_patterns=["*.pt", "rng_state_*", "resume_adapter/**"],
            commit_message=f"Upload Halo 1.3.0 {stage} checkpoint ({final_ckpt.name})",
        )
        pushed_url = f"https://huggingface.co/{push_repo}"
        print(f"[run_modal] Pushed private checkpoint to {pushed_url}", flush=True)

    return {
        "stage": stage,
        "nproc": nproc,
        "smoke": smoke,
        "output_dir": str(out_dir),
        "checkpoint_dir": str(final_ckpt),
        "elapsed_s": elapsed_s,
        "files_count": len(files),
        "pushed_url": pushed_url,
    }


@app.function(
    image=train_image,
    gpu="B200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_stage_b200(
    stage: str = "sft",
    smoke: bool = False,
    model_path: str = "",
    output_name: str = "",
    push_repo: str = "",
    extra_args: list[str] | None = None,
) -> dict:
    return _run_stage_impl(stage, smoke, model_path, output_name, push_repo, extra_args, nproc=8)


@app.function(
    image=train_image,
    gpu="B200:4",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_stage_b200_4(
    stage: str = "sft",
    smoke: bool = False,
    model_path: str = "",
    output_name: str = "",
    push_repo: str = "",
    extra_args: list[str] | None = None,
) -> dict:
    return _run_stage_impl(stage, smoke, model_path, output_name, push_repo, extra_args, nproc=4)


@app.function(
    image=train_image,
    gpu="B200:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=8 * 3600,
)
def run_stage_b200_2(
    stage: str = "sft",
    smoke: bool = False,
    model_path: str = "",
    output_name: str = "",
    push_repo: str = "",
    extra_args: list[str] | None = None,
) -> dict:
    return _run_stage_impl(stage, smoke, model_path, output_name, push_repo, extra_args, nproc=2)


@app.function(
    image=eval_image,
    gpu="B200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_checkpoint_b200(
    model_path: str,
    family: str = "nemotron",
    out_name: str = "eval_3seed.json",
    eval_split: str = "test",
    max_tasks: int = 40,
    seeds: str = "42,43,44",
    reasoning_effort: str = "",
    disable_thinking: bool = False,
    max_tokens: int = 12288,
    concurrency: int = 8,
    save_samples: int = 0,
) -> dict:
    import json
    import urllib.request
    from huggingface_hub import hf_hub_download

    volume.reload()
    model_path = _resolve_ckpt_dir(model_path)
    eval_dir = Path("/mnt/halo/evals")
    eval_dir.mkdir(parents=True, exist_ok=True)

    if eval_split == "test":
        data_file = hf_hub_download(
            repo_id="scarionn/hwe-rl-halo-eval",
            filename="env_rl_test.jsonl",
            repo_type="dataset",
            token=os.environ["HF_TOKEN"],
        )
    else:
        data_file = hf_hub_download(
            repo_id="scarionn/hwe-rl-halo-env-rl",
            filename=f"{eval_split}.jsonl",
            repo_type="dataset",
            token=os.environ["HF_TOKEN"],
        )

    vllm_log = Path("/tmp/vllm_eval.log")
    if family == "nemotron":
        vllm_cmd = [
            "vllm", "serve", model_path,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--max-model-len", "65536",
            "--gpu-memory-utilization", "0.90",
            "--mamba-ssm-cache-dtype", "float32",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "nemotron_v3",
        ]
    else:
        vllm_cmd = [
            "vllm", "serve", model_path,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--max-model-len", "57344",
            "--gpu-memory-utilization", "0.90",
            "--chat-template", "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser", "openai_gptoss",
        ]
    print("[eval_modal] Starting vLLM:", " ".join(vllm_cmd), flush=True)
    log_fh = open(vllm_log, "w", encoding="utf-8")
    srv = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        t0 = time.monotonic()
        while True:
            if srv.poll() is not None:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise RuntimeError(f"vLLM exited early with code {srv.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[eval_modal] vLLM healthy in {time.monotonic() - t0:.1f}s", flush=True)
                        break
            except Exception:
                pass
            if time.monotonic() - t0 > 900:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise TimeoutError("Timed out waiting for vLLM health")
            time.sleep(3)

        out_json = eval_dir / out_name
        eval_cmd = [
            sys.executable, "-u", "/workspace/scripts/hwe_rl/eval_hwe_rtl.py",
            "--model", model_path,
            "--base-url", "http://127.0.0.1:8000/v1",
            "--eval-data", data_file,
            "--seeds", seeds,
            "--max-tasks", str(max_tasks),
            "--max-tokens", str(max_tokens),
            "--concurrency", str(concurrency),
            "--timeout", "360",
            "--output-json", str(out_json),
        ]
        if reasoning_effort:
            eval_cmd.extend(["--reasoning-effort", reasoning_effort])
        if disable_thinking:
            eval_cmd.append("--disable-thinking")
        if save_samples > 0:
            eval_cmd.extend(["--save-samples", str(save_samples)])
        print("[eval_modal] Running:", " ".join(eval_cmd), flush=True)
        subprocess.run(eval_cmd, check=True)
        volume.commit()

        agg = json.loads(out_json.read_text(encoding="utf-8"))
        return {k: v for k, v in agg.items() if k != "records"}
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        log_fh.close()


@app.function(
    image=eval_image,
    gpu="B200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def generate_rollouts_b200(
    model_path: str,
    family: str = "nemotron",
    out_subdir: str = "nemotron-onpolicy-offline-grpo",
    num_samples: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 6144,
    max_tasks: int = 0,
    concurrency: int = 12,
    disable_thinking: bool = False,
    reward_mode: str = "v2",
    self_repair_attempts: int = 0,
    max_no_pass_ratio: float = 0.0,
    push_dataset_repo: str = "",
) -> dict:
    import json
    import urllib.request
    from huggingface_hub import HfApi, hf_hub_download

    volume.reload()
    model_path = _resolve_ckpt_dir(model_path)
    out_dir = Path("/mnt/halo/datasets") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_file = hf_hub_download(
        repo_id="scarionn/hwe-rl-halo-env-rl",
        filename="train.jsonl",
        repo_type="dataset",
        token=os.environ["HF_TOKEN"],
    )

    vllm_log = Path("/tmp/vllm_rollouts.log")
    if family == "nemotron":
        vllm_cmd = [
            "vllm", "serve", model_path,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--max-model-len", "65536",
            "--gpu-memory-utilization", "0.90",
            "--mamba-ssm-cache-dtype", "float32",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "nemotron_v3",
        ]
    else:
        vllm_cmd = [
            "vllm", "serve", model_path,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--max-model-len", "57344",
            "--gpu-memory-utilization", "0.90",
            "--chat-template", "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser", "openai_gptoss",
        ]
    print("[rollouts_modal] Starting vLLM:", " ".join(vllm_cmd), flush=True)
    log_fh = open(vllm_log, "w", encoding="utf-8")
    srv = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        t0 = time.monotonic()
        while True:
            if srv.poll() is not None:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise RuntimeError(f"vLLM exited early with code {srv.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[rollouts_modal] vLLM healthy in {time.monotonic() - t0:.1f}s", flush=True)
                        break
            except Exception:
                pass
            if time.monotonic() - t0 > 900:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise TimeoutError("Timed out waiting for vLLM health")
            time.sleep(3)

        out_jsonl = out_dir / "train.jsonl"
        gen_cmd = [
            sys.executable, "-u", "/workspace/scripts/hwe_rl/generate_onpolicy_offline_grpo.py",
            "--model", model_path,
            "--base-url", "http://127.0.0.1:8000/v1",
            "--input-data", train_file,
            "--output-jsonl", str(out_jsonl),
            "--num-samples", str(num_samples),
            "--temperature", str(temperature),
            "--max-tokens", str(max_tokens),
            "--max-tasks", str(max_tasks),
            "--concurrency", str(concurrency),
            "--reward-mode", reward_mode,
            "--self-repair-attempts", str(self_repair_attempts),
            "--max-no-pass-ratio", str(max_no_pass_ratio),
        ]
        if disable_thinking:
            gen_cmd.append("--disable-thinking")
        print("[rollouts_modal] Running:", " ".join(gen_cmd), flush=True)
        subprocess.run(gen_cmd, check=True)
        volume.commit()

        summary = json.loads(out_jsonl.with_suffix(".summary.json").read_text(encoding="utf-8"))
        if push_dataset_repo:
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(repo_id=push_dataset_repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(
                folder_path=str(out_dir),
                repo_id=push_dataset_repo,
                repo_type="dataset",
                commit_message=f"Upload on-policy Verilator-graded Offline GRPO rollouts ({summary['groups_written']} groups)",
            )
            summary["pushed_dataset_url"] = f"https://huggingface.co/datasets/{push_dataset_repo}"
            print(f"[rollouts_modal] Pushed private dataset to {summary['pushed_dataset_url']}", flush=True)
        return summary
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        log_fh.close()


@app.function(
    image=eval_image,
    gpu="B200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def generate_hindsight_think_b200(
    model_path: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    source_dataset_repo: str = "scarionn/hwe-rl-halo-surgical-sft",
    out_subdir: str = "nemotron-surgical-think-sft",
    push_dataset_repo: str = "scarionn/hwe-rl-halo-surgical-think-sft",
    concurrency: int = 16,
) -> dict:
    import json
    import urllib.request
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    volume.reload()
    model_path = _resolve_ckpt_dir(model_path)
    out_dir = Path("/mnt/halo/datasets") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_file = hf_hub_download(
        repo_id=source_dataset_repo,
        filename="train.jsonl",
        repo_type="dataset",
        token=os.environ["HF_TOKEN"],
    )
    val_file = hf_hub_download(
        repo_id=source_dataset_repo,
        filename="validation.jsonl",
        repo_type="dataset",
        token=os.environ["HF_TOKEN"],
    )

    vllm_log = Path("/tmp/vllm_hindsight.log")
    vllm_cmd = [
        "vllm", "serve", model_path,
        "--host", "127.0.0.1",
        "--port", "8000",
        "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.90",
        "--mamba-ssm-cache-dtype", "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "nemotron_v3",
    ]
    print("[hindsight_modal] Starting vLLM:", " ".join(vllm_cmd), flush=True)
    log_fh = open(vllm_log, "w", encoding="utf-8")
    srv = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        t0 = time.monotonic()
        while True:
            if srv.poll() is not None:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise RuntimeError(f"vLLM exited early with code {srv.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[hindsight_modal] vLLM healthy in {time.monotonic() - t0:.1f}s", flush=True)
                        break
            except Exception:
                pass
            if time.monotonic() - t0 > 900:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise TimeoutError("Timed out waiting for vLLM health")
            time.sleep(3)

        gen_cmd = [
            sys.executable, "-u", "/workspace/scripts/hwe_rl/generate_hindsight_think_sft.py",
            "--model", model_path,
            "--base-url", "http://127.0.0.1:8000/v1",
            "--input-train", train_file,
            "--input-val", val_file,
            "--output-dir", str(out_dir),
            "--concurrency", str(concurrency),
        ]
        print("[hindsight_modal] Running:", " ".join(gen_cmd), flush=True)
        subprocess.run(gen_cmd, check=True)

        # Verify Nemotron chat template renders non-empty <think>...</think> cleanly on generated splits
        tok = AutoTokenizer.from_pretrained(model_path, token=os.environ.get("HF_TOKEN"))
        tpl_ok = 0
        tpl_tot = 0
        sample_asst = ""
        for split_name in ("train.jsonl", "validation.jsonl"):
            for ln in (out_dir / split_name).read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                rendered = tok.apply_chat_template(row["prompt"], tokenize=False)
                if not sample_asst and "<|im_start|>assistant" in rendered:
                    idx = rendered.rfind("<|im_start|>assistant")
                    sample_asst = rendered[idx : idx + 260]
                tpl_tot += 1
                if "<|im_start|>assistant\n<think>" in rendered and "<think></think>" not in rendered and "</think>" in rendered:
                    tpl_ok += 1
        print(f"[hindsight_modal] Sample rendered assistant prefix: {sample_asst!r}", flush=True)
        print(f"[hindsight_modal] Chat-template check: {tpl_ok}/{tpl_tot} rows rendered with non-empty <think>...</think>", flush=True)
        if tpl_ok != tpl_tot:
            raise RuntimeError(f"Chat-template mismatch: only {tpl_ok}/{tpl_tot} rows rendered non-empty <think>...</think>")

        volume.commit()
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        summary["template_verified"] = f"{tpl_ok}/{tpl_tot}"

        if push_dataset_repo:
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(repo_id=push_dataset_repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(
                folder_path=str(out_dir),
                repo_id=push_dataset_repo,
                repo_type="dataset",
                commit_message=(
                    f"Upload grounded hindsight <think> surgical RTL SFT dataset "
                    f"({summary['train_rows']} train, {summary['val_rows']} val, "
                    f"llm_verified={summary['llm_verified_rate']})"
                ),
            )
            summary["pushed_dataset_url"] = f"https://huggingface.co/datasets/{push_dataset_repo}"
            print(f"[hindsight_modal] Pushed private dataset to {summary['pushed_dataset_url']}", flush=True)
        return summary
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        log_fh.close()


@app.function(
    image=eval_image,
    gpu="B200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def eval_agent_b200(
    model_path: str,
    out_name: str = "eval_agent_3seed.json",
    eval_split: str = "test",
    max_tasks: int = 40,
    seeds: str = "42,43,44",
    max_turns: int = 10,
    max_tokens: int = 3072,
    temperature: float = 0.6,
    concurrency: int = 8,
    disable_thinking: bool = False,
    save_traj_subdir: str = "",
    push_dataset_repo: str = "",
) -> dict:
    import json
    import urllib.request
    from huggingface_hub import HfApi, hf_hub_download

    volume.reload()
    model_path = _resolve_ckpt_dir(model_path)
    eval_dir = Path("/mnt/halo/evals")
    eval_dir.mkdir(parents=True, exist_ok=True)

    if eval_split == "test":
        data_file = hf_hub_download(
            repo_id="scarionn/hwe-rl-halo-eval",
            filename="env_rl_test.jsonl",
            repo_type="dataset",
            token=os.environ["HF_TOKEN"],
        )
    else:
        data_file = hf_hub_download(
            repo_id="scarionn/hwe-rl-halo-env-rl",
            filename=f"{eval_split}.jsonl",
            repo_type="dataset",
            token=os.environ["HF_TOKEN"],
        )

    vllm_log = Path("/tmp/vllm_agent_eval.log")
    vllm_cmd = [
        "vllm", "serve", model_path,
        "--host", "127.0.0.1",
        "--port", "8000",
        "--max-model-len", "65536",
        "--gpu-memory-utilization", "0.90",
        "--mamba-ssm-cache-dtype", "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "nemotron_v3",
    ]
    print("[eval_agent_modal] Starting vLLM:", " ".join(vllm_cmd), flush=True)
    log_fh = open(vllm_log, "w", encoding="utf-8")
    srv = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        t0 = time.monotonic()
        while True:
            if srv.poll() is not None:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise RuntimeError(f"vLLM exited early with code {srv.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[eval_agent_modal] vLLM healthy in {time.monotonic() - t0:.1f}s", flush=True)
                        break
            except Exception:
                pass
            if time.monotonic() - t0 > 900:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise TimeoutError("Timed out waiting for vLLM health")
            time.sleep(3)

        out_json = eval_dir / out_name
        cmd = [
            sys.executable, "-u", "/workspace/scripts/hwe_rl/eval_hwe_rtl_agent.py",
            "--model", model_path,
            "--base-url", "http://127.0.0.1:8000/v1",
            "--eval-data", data_file,
            "--seeds", seeds,
            "--max-tasks", str(max_tasks),
            "--max-turns", str(max_turns),
            "--max-tokens", str(max_tokens),
            "--temperature", str(temperature),
            "--concurrency", str(concurrency),
            "--output-json", str(out_json),
        ]
        if disable_thinking:
            cmd.append("--disable-thinking")
        traj_dir = None
        if save_traj_subdir:
            traj_dir = Path("/mnt/halo/datasets") / save_traj_subdir
            traj_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--save-trajectories", str(traj_dir / "trajectories.jsonl")])

        print("[eval_agent_modal] Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        volume.commit()

        agg = json.loads(out_json.read_text(encoding="utf-8"))
        summary = {k: v for k, v in agg.items() if k != "records"}
        if push_dataset_repo and traj_dir is not None:
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(repo_id=push_dataset_repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(
                folder_path=str(traj_dir),
                repo_id=push_dataset_repo,
                repo_type="dataset",
                commit_message=f"Upload multi-turn Verilator agent trajectories ({summary['mean_verilator_pass_rate']})",
            )
            summary["pushed_dataset_url"] = f"https://huggingface.co/datasets/{push_dataset_repo}"
        return summary
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        log_fh.close()


@app.function(
    image=eval_image,
    gpu="B200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def eval_sanity_b200(
    model_path: str,
    out_name: str = "eval_sanity.json",
    n_gsm8k: int = 100,
    n_mmlu: int = 100,
    max_tokens: int = 2048,
    concurrency: int = 16,
) -> dict:
    import json
    import urllib.request

    volume.reload()
    model_path = _resolve_ckpt_dir(model_path)
    eval_dir = Path("/mnt/halo/evals")
    eval_dir.mkdir(parents=True, exist_ok=True)

    vllm_log = Path("/tmp/vllm_sanity_eval.log")
    vllm_cmd = [
        "vllm", "serve", model_path,
        "--host", "127.0.0.1",
        "--port", "8000",
        "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.90",
        "--mamba-ssm-cache-dtype", "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "nemotron_v3",
    ]
    print("[eval_sanity_modal] Starting vLLM:", " ".join(vllm_cmd), flush=True)
    log_fh = open(vllm_log, "w", encoding="utf-8")
    srv = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        t0 = time.monotonic()
        while True:
            if srv.poll() is not None:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise RuntimeError(f"vLLM exited early with code {srv.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[eval_sanity_modal] vLLM healthy in {time.monotonic() - t0:.1f}s", flush=True)
                        break
            except Exception:
                pass
            if time.monotonic() - t0 > 900:
                print(vllm_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
                raise TimeoutError("Timed out waiting for vLLM health")
            time.sleep(3)

        out_json = eval_dir / out_name
        cmd = [
            sys.executable, "-u", "/workspace/scripts/hwe_rl/eval_general_sanity.py",
            "--model", model_path,
            "--base-url", "http://127.0.0.1:8000/v1",
            "--n-gsm8k", str(n_gsm8k),
            "--n-mmlu", str(n_mmlu),
            "--max-tokens", str(max_tokens),
            "--concurrency", str(concurrency),
            "--output-json", str(out_json),
        ]
        print("[eval_sanity_modal] Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        volume.commit()
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        log_fh.close()


@app.local_entrypoint()
def eval_sanity_main(
    model_path: str,
    out_name: str = "eval_sanity.json",
    n_gsm8k: int = 100,
    n_mmlu: int = 100,
    max_tokens: int = 2048,
    concurrency: int = 16,
) -> None:
    res = eval_sanity_b200.remote(
        model_path=model_path,
        out_name=out_name,
        n_gsm8k=n_gsm8k,
        n_mmlu=n_mmlu,
        max_tokens=max_tokens,
        concurrency=concurrency,
    )
    print("[eval_sanity_modal] SUMMARY:", res)


@app.local_entrypoint()
def eval_agent_main(
    model_path: str,
    out_name: str = "eval_agent_3seed.json",
    eval_split: str = "test",
    max_tasks: int = 40,
    seeds: str = "42,43,44",
    max_turns: int = 10,
    max_tokens: int = 3072,
    temperature: float = 0.6,
    concurrency: int = 8,
    disable_thinking: bool = False,
    save_traj_subdir: str = "",
    push_dataset_repo: str = "",
) -> None:
    res = eval_agent_b200.remote(
        model_path=model_path,
        out_name=out_name,
        eval_split=eval_split,
        max_tasks=max_tasks,
        seeds=seeds,
        max_turns=max_turns,
        max_tokens=max_tokens,
        temperature=temperature,
        concurrency=concurrency,
        disable_thinking=disable_thinking,
        save_traj_subdir=save_traj_subdir,
        push_dataset_repo=push_dataset_repo,
    )
    print("[eval_agent_modal] AGGREGATE:", res)


@app.local_entrypoint()
def main(
    stage: str = "sft",
    smoke: bool = False,
    model_path: str = "",
    output_name: str = "",
    push_repo: str = "",
    gpus: int = 4,
) -> None:
    fn = {8: run_stage_b200, 4: run_stage_b200_4, 2: run_stage_b200_2}.get(gpus)
    if fn is None:
        raise ValueError(f"--gpus must be 2, 4, or 8, got {gpus}")
    res = fn.remote(
        stage=stage,
        smoke=smoke,
        model_path=model_path,
        output_name=output_name,
        push_repo=push_repo,
    )
    print("[run_modal] RESULT:", res)


@app.local_entrypoint()
def eval_main(
    model_path: str,
    family: str = "nemotron",
    out_name: str = "eval_3seed.json",
    eval_split: str = "test",
    max_tasks: int = 40,
    seeds: str = "42,43,44",
    reasoning_effort: str = "",
    disable_thinking: bool = False,
    max_tokens: int = 12288,
    concurrency: int = 8,
    save_samples: int = 0,
) -> None:
    res = eval_checkpoint_b200.remote(
        model_path=model_path,
        family=family,
        out_name=out_name,
        eval_split=eval_split,
        max_tasks=max_tasks,
        seeds=seeds,
        reasoning_effort=reasoning_effort,
        disable_thinking=disable_thinking,
        max_tokens=max_tokens,
        concurrency=concurrency,
        save_samples=save_samples,
    )
    print("[eval_modal] AGGREGATE:", res)


@app.local_entrypoint()
def rollouts_main(
    model_path: str,
    family: str = "nemotron",
    out_subdir: str = "nemotron-think-onpolicy-grpo",
    num_samples: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 6144,
    max_tasks: int = 0,
    concurrency: int = 12,
    disable_thinking: bool = False,
    reward_mode: str = "v2",
    self_repair_attempts: int = 0,
    max_no_pass_ratio: float = 0.0,
    push_dataset_repo: str = "",
) -> None:
    res = generate_rollouts_b200.remote(
        model_path=model_path,
        family=family,
        out_subdir=out_subdir,
        num_samples=num_samples,
        temperature=temperature,
        max_tokens=max_tokens,
        max_tasks=max_tasks,
        concurrency=concurrency,
        disable_thinking=disable_thinking,
        reward_mode=reward_mode,
        self_repair_attempts=self_repair_attempts,
        max_no_pass_ratio=max_no_pass_ratio,
        push_dataset_repo=push_dataset_repo,
    )
    print("[rollouts_modal] SUMMARY:", res)


@app.function(
    image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "hf_transfer"),
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
    env={"HF_HUB_ENABLE_HF_TRANSFER": "1"},
)
def push_ckpt_cpu(
    ckpt_path: str,
    push_repo: str,
    private: bool = True,
    commit_message: str = "Upload Halo 1.3.0 Nemotron-3.5-Lightning checkpoint",
) -> dict:
    from huggingface_hub import HfApi

    volume.reload()
    resolved = Path(_resolve_ckpt_dir(ckpt_path))
    if not resolved.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {resolved}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=push_repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(resolved),
        repo_id=push_repo,
        repo_type="model",
        ignore_patterns=["*.pt", "rng_state_*", "resume_adapter/**", "optimizer*", "scheduler*"],
        commit_message=commit_message,
    )
    url = f"https://huggingface.co/{push_repo}"
    print(f"[push_ckpt_cpu] Uploaded {resolved} -> {url} (private={private})", flush=True)
    return {"ckpt_path": str(resolved), "repo": push_repo, "private": private, "url": url}


@app.local_entrypoint()
def push_ckpt_main(
    ckpt_path: str,
    push_repo: str,
    private: bool = True,
    commit_message: str = "Upload Halo 1.3.0 Nemotron-3.5-Lightning final champion checkpoint (Stage 4 Tool-RFT v2 Ep2 ckpt-70)",
) -> None:
    res = push_ckpt_cpu.remote(
        ckpt_path=ckpt_path,
        push_repo=push_repo,
        private=private,
        commit_message=commit_message,
    )
    print("[push_ckpt_cpu] RESULT:", res)


@app.local_entrypoint()
def hindsight_main(
    model_path: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    source_dataset_repo: str = "scarionn/hwe-rl-halo-surgical-sft",
    out_subdir: str = "nemotron-surgical-think-sft",
    push_dataset_repo: str = "scarionn/hwe-rl-halo-surgical-think-sft",
    concurrency: int = 16,
) -> None:
    res = generate_hindsight_think_b200.remote(
        model_path=model_path,
        source_dataset_repo=source_dataset_repo,
        out_subdir=out_subdir,
        push_dataset_repo=push_dataset_repo,
        concurrency=concurrency,
    )
    print("[hindsight_modal] SUMMARY:", res)
