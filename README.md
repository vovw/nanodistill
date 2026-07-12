# nanodistil

The simplest, hackable training loop for **on-policy self-distillation (OPSD)** of LLMs.
One model, one GPU, one file. In the spirit of [nanoGPT](https://github.com/karpathy/nanoGPT).

The model teaches itself: sample a rollout from the *student* (the model, given just the
problem), then re-score that same rollout under a *teacher* view (the **same frozen initial
weights**, given the problem **plus the reference solution** in context), and minimize the
per-token forward KL between the two next-token distributions. No external teacher, no
reward model, no verifier. Dense per-token supervision on on-policy data — the good parts
of SFT and RL without the exposure bias of the former or the sparse rewards of the latter.

```
loss = (1/|y|) Σ_t clip_pointwise( KL( p_frozen(·|problem, solution, y_<t) ‖ p_θ(·|problem, y_<t) ), τ )
        with y ~ p_θ(·|problem)
```

Faithful reimplementation of **Self-Distilled Reasoner** ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734),
Zhao et al.) — see [their official repo](https://github.com/siyan-zhao/OPSD) — squeezed onto a
single H100 with vLLM colocated for rollouts and LoRA so the frozen teacher and the training
student share one copy of the base weights (teacher = adapters disabled).

## Why this recipe

Compared on Qwen3-1.7B (the scale this repo targets), the paper reports Avg@12 on
AIME24 / AIME25 / HMMT25:

| method | AIME24 | AIME25 | HMMT25 | avg |
|---|---|---|---|---|
| base            | 51.5 | 36.7 | 23.1 | 37.1 |
| +SFT            | 48.4 | 36.3 | 22.7 | 35.8 |
| +GRPO (500 steps, 8×16k-tok rollouts) | 51.1 | 38.3 | 23.7 | 37.7 |
| **+OPSD (100 steps, 1×1k-tok rollout)** | **57.2** | **43.9** | **29.2** | **43.4** |

~128× fewer sampled tokens than GRPO, and the biggest gains are at the smallest scale —
exactly the nano regime.

## Setup

```bash
uv venv .venv && source .venv/bin/activate
uv pip install vllm transformers datasets accelerate peft math-verify wandb
```

## Train

```bash
python train.py                      # defaults = paper's Qwen3-1.7B recipe
python train.py --max_steps=100 --batch_size=32 --lr=5e-6   # override anything
python train.py --distill_top_k=64   # teacher top-64 tokens + one exact tail bucket
python train.py --gpus=8             # 7× vLLM data parallel, training on GPU 7
```

The defaults follow the paper: Qwen3-1.7B, LoRA r=64/α=128 on all proj layers,
AdamW lr 5e-6, grad-clip 0.1, effective batch 32 prompts × 1 rollout × 1024 tokens,
sampling temp 1.1 / top-p 0.95 / top-k 20, student thinking-off / teacher thinking-on,
forward KL (β=0) on the **full vocabulary** with pointwise clip τ=0.05, teacher frozen
at the initial policy, ~100 steps. Training data: the paper's own
[`siyanzhao/Openthoughts_math_30k_opsd`](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd)
(OpenThoughts math problems + reference solutions).

### Top-k distillation

`--distill_top_k=K` changes the distillation objective from the full vocabulary to the
teacher's top-K tokens plus one tail bucket. The tail bucket contains the exact summed
probability of every omitted token under both teacher and student, so the projected
distributions remain normalized and no probability mass is discarded. `0` (the default)
means full-vocabulary distillation. This option is separate from `--top_k`, which controls
rollout sampling.

Run matched ablations concurrently across local GPUs:

```bash
python ablate_topk.py --top-ks 0,4,16,64,256 --gpus 0,1,2,3,4 \
  --max-steps 100 -- --batch_size=32 --max_new_tokens=1024
```

Each run writes its config, checkpoints, and a log under `out/topk_ablation/`.

## Eval

The metric to climb is **AIME25 avg@8** (thinking mode on), with AIME24 / HMMT-Feb-25 /
MATH-500 available for more signal:

```bash
python evals.py --bench=aime25 --n=8                    # base model
python evals.py --bench=aime25 --n=8 --adapter=out/adapter_step100
python evals.py --bench=math500 --n=1 --limit=100 --max_new_tokens=4096  # fast smoke signal
```

Grading uses [math-verify](https://github.com/huggingface/Math-Verify) on the last `\boxed{}`.
Expect high variance on AIME (30 problems!) — always compare avg@n, n≥8, same seed set.

## How it fits in one GPU

- **vLLM colocate** (`gpu_memory_utilization≈0.35`) serves rollouts; the LoRA adapter is
  saved and hot-swapped into vLLM every step, so generation is always on-policy.
- With `--gpus=N`, the last GPU trains and the other N-1 GPUs run data-parallel vLLM
  replicas (`gpu_memory_utilization=0.85`). Requests are length-balanced across
  replicas, and dedicated replicas use CUDA graphs for faster decode. `--gpus=2`
  gives one GPU to each role.
- **One copy of base weights** on the training side: the student is base+LoRA; the teacher
  is the same module with `disable_adapter()` + `no_grad` — the frozen initial policy, free.
- Full-vocab KL is computed in **position chunks** so the fp32 `[B, T, 151k]` tensors never
  materialize all at once.

## Reproduction status (single H100, 2026-07-10 — in progress)

100-step run (`out/opsd_run1`, paper defaults) vs base Qwen3-1.7B, our eval harness:

| checkpoint | AIME25 avg@8 | notes |
|---|---|---|
| base       | 40.4 | 28.7k-token budget; identical (40.42, 2/240 truncated) at the paper's 38.9k budget |
| step 40    | 40.0 | 28.7k budget |
| step 60    | 40.0 | 28.7k budget |
| **step 100** | **42.1** | 28.7k budget; full-budget rerun pending |

Observations so far: +1.7 avg@8 over base (vs the paper's +7.2 avg@12 from a
best-of-5-checkpoints selection, whose own fkl ablation swings 43.9→41.1 between
steps 50→100). Our baseline is 3.7pts above theirs. Training itself matches the
paper's fingerprints (unclipped teacher/student fKL ≈ 0.85 on rollouts, heavy-tailed
per-token KL, grad-norm 0.15→0.05 over 100 steps, rollout lengths grow ~25k→31k/batch).
Next: full-budget step-100 eval, AIME24/HMMT25 A/B, longer run with fast-proxy
checkpoint selection, n=16 on finalists.

## Files

- `train.py` — the whole OPSD loop (~400 lines): data, rollouts, dual scoring, loss, LoRA updates.
- `ablate_topk.py` — launch matched top-k runs concurrently across isolated GPUs.
- `evals.py` — vLLM batch eval on AIME24/25, HMMT-Feb-25, MATH-500 with math-verify grading.

## Roadmap / extensions (the rest of the 2026 self-distillation family)

- **SDPO** ([arXiv:2601.20802](https://arxiv.org/abs/2601.20802)): privileged info = environment
  feedback (test errors, a successful sibling rollout); reverse-KL top-K+tail against an EMA
  self-teacher; drop-in replacement for GRPO advantages. Caveat: gains shrink below ~4B.
- **GATES** ([arXiv:2602.20574](https://arxiv.org/abs/2602.20574)): when the privileged context
  can be wrong (no labels), gate each question by ≥τ/k tutor-rollout answer consensus before
  distilling; off-policy NLL on gated tutor trajectories (λ=1.0) + on-policy term (λ=0.1).
- **CRISP** ([arXiv:2603.05433](https://arxiv.org/abs/2603.05433)): privileged info = just the
  instruction "be concise"; reverse KL compresses reasoning length with zero labels.
