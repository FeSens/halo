# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `nebius`, `modal`
- Team lead: `@FeSens`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

We post-train `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo 1.3.0 using EP LoRA across attention, Mamba-2 (`in_proj`/`out_proj`), and all 128 routed MoE experts (`r=32, alpha=64`, `merge_expert_lora_on_save: true`): Stage 1 LoRA SFT on `scarionn/hwe-rl-halo-sft`, followed by Stage 2 LoRA SMPO (`scarionn/hwe-rl-halo-dpo-code-gold`) and Stage 2b on-policy Verilator-graded LoRA Offline GRPO (`scripts/hwe_rl/generate_onpolicy_offline_grpo.py`). Training targets verifiable RV32IM RISC-V RTL optimization and formal/cosim bug repair.

## Result

- Metric: Verilator `-Wall` RTL pass rate (fraction) on 40 held-out RV32IM tasks (10 repair, 30 optimize; `scarionn/hwe-rl-halo-eval`), 3 seeds (`42, 43, 44`), `temperature=0.6`, `max_tokens=12288`, vLLM 0.32.0 on 1× B200.
- Baseline (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`): **`0.025`** (`2.5%`, identical across all 3 seeds; artifact `competition/artifacts/eval_nemotron_base_3seed.json`).
- Post-trained: pending completion of Stage 1 LoRA SFT + Stage 2 SMPO + Stage 2b On-Policy Offline GRPO.

## How to reproduce

```bash
python scripts/hwe_rl/eval_hwe_rtl.py --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --base-url http://127.0.0.1:8000/v1 --eval-data env_rl_test.jsonl --seeds 42,43,44 --max-tasks 40 --max-tokens 12288 --concurrency 8 --timeout 360 --output-json /tmp/eval_3seed.json
```

Evaluation runs on 1× B200 (~15 min per 3-seed eval once cached); training runs on 4× B200 (`EP=4`, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@FeSens, 2026-12-02`
