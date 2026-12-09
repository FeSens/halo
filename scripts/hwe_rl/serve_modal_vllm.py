#!/usr/bin/env python3
"""Live Modal B200:1 OpenAI-compatible vLLM web server for Nemotron-3.5-Lightning checkpoints.

Serves either Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` or any folded Halo 1.3.0
checkpoint on the `halo-runs` Volume over HTTPS with `--enable-auto-tool-choice`,
`--tool-call-parser qwen3_coder`, and `--reasoning-parser nemotron_v3`. Scales to 0 automatically
after `scaledown_window` seconds of inactivity so GPU credits are billed ONLY during active
tournament / eval bursts.

Deploy:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy scripts/hwe_rl/serve_modal_vllm.py

Override checkpoint via env var before deploying:
    NEMOTRON_SERVE_MODEL=/mnt/halo/checkpoints/nemotron-stage2b-think-onpolicy-grpo/checkpoint-126 \
      MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy scripts/hwe_rl/serve_modal_vllm.py
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

MODEL_PATH = os.environ.get(
    "NEMOTRON_SERVE_MODEL",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
)
APP_NAME = os.environ.get("NEMOTRON_SERVE_APP", "halo-nemotron-vllm-serve")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

serve_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "apt-get update -qq && apt-get install -y -qq python-is-python3 && rm -rf /var/lib/apt/lists/*",
        "ln -sf $(command -v python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' huggingface_hub",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "NEMOTRON_SERVE_MODEL": MODEL_PATH,
        }
    )
)


def _resolve_ckpt(path: str) -> str:
    p = Path(path)
    if p.is_dir() and not (p / "config.json").exists():
        ckpts = sorted(
            (c for c in p.glob("checkpoint-*") if c.is_dir() and c.name.split("-")[-1].isdigit()),
            key=lambda c: int(c.name.split("-")[-1]),
        )
        if ckpts:
            return str(ckpts[-1])
    return path


@app.function(
    image=serve_image,
    gpu="B200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=240,
    timeout=60 * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=900)
def serve_vllm():
    volume.reload()
    resolved = _resolve_ckpt(os.environ.get("NEMOTRON_SERVE_MODEL", MODEL_PATH))
    cmd = [
        "vllm",
        "serve",
        resolved,
        "--served-model-name",
        "nemotron",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--max-model-len",
        "65536",
        "--gpu-memory-utilization",
        "0.90",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "nemotron_v3",
    ]
    print("[serve_modal_vllm] Launching:", " ".join(cmd), flush=True)
    subprocess.Popen(cmd)
