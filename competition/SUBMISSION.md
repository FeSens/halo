# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: `modal`
- Team lead: `@FeSens`
- Branch of the public fork that holds the final code: `ft-nemotron`
- Writeup: `https://huggingface.co/spaces/scarionn/hwe-rl-nemotron-halo-writeup`
- X post: `https://x.com/reasoningTokens/status/2132455708629012832`

## What changed and why

We post-train `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (3B active / 31.6B total hybrid Mamba-2 + MoE + Attention) exclusively with **EP=4 LoRA in official Halo 1.3.0** (`r=32, alpha=64, merge_expert_lora_on_save: true`) on Modal `B200:4` for verifiable RISC-V RV32IM RTL optimization, Verilator `-Wall` repair, interactive EDA tool use, and closed-loop FPGA CPU evolution (`auto-arch-tournament`):

1. **Stage 1b — Hindsight Surgical-Think LoRA SFT** (`nemotron_stage1b_surgical_think_sft_b200_lora.yaml`, `scarionn/hwe-rl-halo-surgical-think-sft`): pairs concise Verilator-verified RTL diffs with grounded hindsight `<think>` traces.
2. **Stage 2b — Pure On-Policy Verilator LoRA Offline GRPO** (`nemotron_stage2b_onpolicy_grpo_b200_lora.yaml`, `scarionn/hwe-rl-nemotron-think-onpolicy-grpo`, DAPO + `quantile_norm`): lifted 1-shot strict `git apply` from `0.0167` to `0.2417` and slashed truncation from `0.6333` to `0.0167`. (An ablation mixing off-policy gold with `z_norm` collapsed to `0.0083`, proving pure on-policy data is critical under `kl_beta=0`.)
3. **Stage 4 — ReST^EM Multi-Turn EDA Tool-Use LoRA RFT v2** (`nemotron_stage4_tool_rft_v2_b200_lora.yaml`, `scarionn/hwe-rl-nemotron-tool-rft`): uses Halo 1.3.0 native `tools_field: tools` + `interleaved_thinking: true` + `train_on_completions_only: true` on zero-`lint_off` pure on-policy passes, Verilator self-repairs, and 105-check `riscv-formal` + FPGA tournament passes. Final checkpoint: `scarionn/hwe-rl-nemotron-3.5-lightning-rlvr` (Ep 2 `ckpt-70`, val loss minimum `0.2840`).

## Result

- **Headline metric:** Multi-turn Verilator `-Wall` RTL pass rate (strict zero added `verilator lint_off` pragmas) on 40 unseen `rep6` RV32IM tasks (30 optimize, 10 repair; `scarionn/hwe-rl-halo-eval`), 3 seeds (`42, 43, 44`), `max_turns=10`, `max_tokens=3072`, `temperature=0.6`, Thinking ON, vLLM 0.32.0 on 1× B200.
  - **Baseline (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`):** **`0.0167`** (`pass@3 = 0.05`, `edit_applied = 0.0417`, `self_repair = 0.0083`, `optimize = 0.0111`, `repair = 0.0333`, `mean_score = 0.0108`).
  - **Post-trained (`scarionn/hwe-rl-nemotron-3.5-lightning-rlvr`):** **`0.2667` (`16.0×` Base)** (`pass@3 = 0.575`, `edit_applied = 0.875`, `self_repair = 0.15`, `optimize = 0.3`, `repair = 0.1667`, `mean_score = 0.1942`).
- **Live closed-loop `auto-arch-tournament` (Verilator `-Wall` → 5-ELF RVFI `cosim` + CoreMark CRC → 105-check `riscv-formal` → 3-seed Tang Nano 20K FPGA P&R):** Base `edit=0.1667 / cosim=0.0833 / formal=0.0833 / reward=0.0775` → Post-trained **`edit=0.75 / cosim=0.35 / formal=0.25 / reward=0.296`**, producing an audited winner at `303.37` iter/s and `8704` LUT4 (`-1176` LUT4 vs baseline; Stage 3 `ckpt-87` also reached `317.73` iter/s).
- **General-capability sanity check (zero catastrophic forgetting):** GSM8K `0.98` → **`0.98`**; MMLU CS+EE `0.88` → **`0.87`**.

## How to reproduce

Serve the model with vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `--max-model-len 65536 --mamba-ssm-cache-dtype float32 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3`), then run on 1× B200 (~12 min):

```bash
python scripts/hwe_rl/eval_hwe_rtl_agent.py --model scarionn/hwe-rl-nemotron-3.5-lightning-rlvr --base-url http://127.0.0.1:8000/v1 --eval-data hf://scarionn/hwe-rl-halo-eval/env_rl_test.jsonl --seeds 42,43,44 --max-tasks 40 --max-turns 10 --max-tokens 3072 --temperature 0.6 --concurrency 8 --output-json /tmp/eval_agent_3seed.json
```

## What it builds on

- `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- `https://github.com/whitecircle/halo`
- `https://github.com/FeSens/auto-arch-tournament`
- `https://github.com/YosysHQ/riscv-formal`
- `https://github.com/verilator/verilator`
- `https://github.com/YosysHQ/oss-cad-suite-build`

## Limits

Evaluated on 5-stage RV32IM cores (`auto-arch-tournament`); external production SoCs (e.g., Ibex, OpenTitan, Chisel) were not tested. Single-shot ~35k-token full RTL dumps hit Mamba-2 state-compression limits (`oneshot_apply = 0.075`, `oneshot_trunc = 0.075`, still far ahead of Base `0.0167` / `0.6333`), motivating multi-turn RTL tools. Live tournament loops used 5 compact tools without in-loop `riscv-formal`. Manual audit of `R1S1` (`reg_file.sv`) notes `genvar i=0` alongside `assign regs[0]=0` was constant-folded cleanly by Yosys because `regs[0]` is never read. All GPU runs used NVIDIA B200 on Modal.

## Acknowledgment

- Rules read and accepted by: `@FeSens, 2026-12-02`
