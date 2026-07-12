"""
nanodistil: on-policy self-distillation (OPSD) in one file.

The model teaches itself. Each step:
  1. sample rollouts y ~ p_theta(.|problem)                       [student view, vLLM]
  2. score y under p_frozen(.|problem, reference solution)        [teacher view = same
     initial weights + privileged info; LoRA adapters disabled]
  3. minimize per-token forward KL(teacher || student), either over the full
     vocabulary or the teacher's top-k tokens plus an exact tail bucket,
     with each pointwise contribution clipped at tau.

Faithful to "Self-Distilled Reasoner" (arXiv:2601.18734) and its official repo
(github.com/siyan-zhao/OPSD), squeezed onto a single GPU: vLLM colocated for
generation (LoRA hot-swapped every step so rollouts stay on-policy), and one
copy of the base weights serving both student (adapters on) and teacher
(adapters off + no_grad).

Run: python train.py [--key=value ...]
"""

import argparse
import concurrent.futures
import dataclasses
import json
import math
import os
import time

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# config (defaults = the paper's Qwen3-1.7B recipe)


@dataclasses.dataclass
class Config:
    model: str = "Qwen/Qwen3-1.7B"
    dataset: str = "siyanzhao/Openthoughts_math_30k_opsd"
    out_dir: str = "out"
    seed: int = 0

    # objective: generalized JSD with beta=0 == forward KL(teacher || student)
    beta: float = 0.0
    token_clip: float = 0.05     # pointwise (per-vocab-entry) divergence clip, tau
    distill_top_k: int = 0       # 0 = full vocab; >0 = teacher top-k + tail bucket
    temperature: float = 1.1     # rollout sampling temp; logits are scaled by it too
    top_p: float = 0.95
    top_k: int = 20              # rollout sampling top-k (not distill_top_k)
    max_new_tokens: int = 1024   # short on-policy rollouts are enough (paper Fig. 5)
    student_thinking: bool = False
    teacher_thinking: bool = True

    # optimization
    lr: float = 5e-6
    weight_decay: float = 0.0
    grad_clip: float = 0.1
    batch_size: int = 32         # prompts per step (1 rollout each)
    micro_batch_size: int = 2    # sequences per forward/backward
    max_steps: int = 100
    save_every: int = 20

    # LoRA (teacher = same weights with adapters disabled)
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.0

    # memory
    gpus: int = 1                # last GPU trains; the rest are vLLM data-parallel replicas
    vllm_gpu_frac: float = 0.0   # 0 = auto (0.35 colocated, 0.85 dedicated)
    max_prompt_len: int = 2048   # teacher prompt incl. reference solution
    logit_chunk: int = 128       # positions per full-vocab loss chunk

    log_every: int = 1
    wandb_project: str = ""      # set to enable wandb


def parse_config() -> Config:
    cfg = Config()
    p = argparse.ArgumentParser()
    for f in dataclasses.fields(Config):
        if f.type == "bool":
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"),
                           default=getattr(cfg, f.name))
        else:
            p.add_argument(f"--{f.name}", type=type(getattr(cfg, f.name)),
                           default=getattr(cfg, f.name))
    return Config(**vars(p.parse_args()))


# ----------------------------------------------------------------------------
# prompts (verbatim from the official OPSD collator)

TRANSITION_PROMPT = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)


def student_prompt(tok, problem, thinking):
    msg = f"Problem: {problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)


def teacher_prompt(tok, problem, solution, thinking):
    msg = (
        f"Problem: {problem}\n\n"
        f"Here is a reference solution to this problem:\n"
        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
        f"{TRANSITION_PROMPT}\n"
        f"Please reason step by step, and put your final answer within \\boxed{{}}."
    )
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)


def balanced_prompt_shards(prompts, n_shards, weights=None):
    """Split prompts across workers while keeping estimated prefill balanced."""
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    if weights is not None and len(weights) != len(prompts):
        raise ValueError("weights must have one entry per prompt")
    shards = [[] for _ in range(min(n_shards, len(prompts)))]
    loads = [0] * len(shards)
    load_for = weights if weights is not None else [len(prompt) for prompt in prompts]
    for index in sorted(range(len(prompts)), key=load_for.__getitem__, reverse=True):
        shard = min(range(len(shards)), key=loads.__getitem__)
        shards[shard].append((index, prompts[index]))
        loads[shard] += load_for[index]
    return shards


# ----------------------------------------------------------------------------
# loss: token-averaged generalized JSD, pointwise-clipped


def topk_with_tail_log_probs(student_logits, teacher_logits, k, temperature):
    """Teacher top-k tokens plus one bucket containing all omitted probability."""
    s, t = student_logits.float() / temperature, teacher_logits.float() / temperature
    if k <= 0 or k >= t.shape[-1]:
        return F.log_softmax(s, -1), F.log_softmax(t, -1)
    ids = t.topk(k, dim=-1).indices
    tail = torch.ones_like(t, dtype=torch.bool).scatter_(-1, ids, False)
    def project(x):
        top = x.gather(-1, ids)
        other = x.masked_fill(~tail, -torch.inf).logsumexp(-1, keepdim=True)
        return F.log_softmax(torch.cat([top, other], -1), -1)
    return project(s), project(t)


def jsd_loss(student_logits, teacher_logits, beta, tau, temperature, top_k=0):
    """[N, V] completion logits -> per-position divergence [N]."""
    s, t = topk_with_tail_log_probs(
        student_logits, teacher_logits, top_k, temperature)
    if beta == 0.0:      # forward KL(teacher || student)
        pointwise = F.kl_div(s, t, reduction="none", log_target=True)
    elif beta == 1.0:    # reverse KL(student || teacher)
        pointwise = F.kl_div(t, s, reduction="none", log_target=True)
    else:                # generalized JSD against the beta-mixture
        m = torch.logsumexp(torch.stack([s + math.log(1 - beta), t + math.log(beta)]), dim=0)
        pointwise = beta * F.kl_div(m, t, reduction="none", log_target=True) \
            + (1 - beta) * F.kl_div(m, s, reduction="none", log_target=True)
    if tau is not None and tau > 0:
        pointwise = pointwise.clamp(max=tau)  # tame heavy-tailed stylistic tokens
    return pointwise.sum(-1)  # per-position divergence [N]


# ----------------------------------------------------------------------------

def main():
    cfg = parse_config()
    if cfg.distill_top_k < 0:
        raise ValueError("distill_top_k must be >= 0 (0 means full vocabulary)")
    if cfg.gpus < 1 or torch.cuda.device_count() < cfg.gpus:
        raise ValueError("gpus must be positive and no greater than the visible GPU count")
    if cfg.vllm_gpu_frac <= 0:
        cfg.vllm_gpu_frac = 0.35 if cfg.gpus == 1 else 0.85
    if cfg.batch_size < 1 or cfg.micro_batch_size < 1:
        raise ValueError("batch_size and micro_batch_size must be positive")
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    generation_gpus = max(1, cfg.gpus - 1)
    device = f"cuda:{cfg.gpus - 1}"

    run = None
    if cfg.wandb_project:
        import wandb
        run = wandb.init(project=cfg.wandb_project, config=dataclasses.asdict(cfg))

    # ---- vLLM generator(s), LoRA hot-swapped each step
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llms = [
        LLM(model=cfg.model, gpu_memory_utilization=cfg.vllm_gpu_frac,
            enable_lora=True, max_lora_rank=cfg.lora_r,
            max_model_len=cfg.max_prompt_len + cfg.max_new_tokens,
            dtype="bfloat16", seed=cfg.seed,
            # CUDA graphs substantially improve decode throughput. Keep eager
            # mode for the colocated single-GPU configuration to leave room for
            # the Transformers training model.
            enforce_eager=(cfg.gpus == 1), device_ids=[gpu])
        for gpu in range(generation_gpus)
    ]
    sampling = SamplingParams(temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k,
                              max_tokens=cfg.max_new_tokens, seed=None)

    # ---- training model: base (frozen teacher) + LoRA (student)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    base = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to(device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(base, lora)
    model.train()
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)

    # ---- data
    from datasets import load_dataset
    ds = load_dataset(cfg.dataset, split="train").shuffle(seed=cfg.seed)

    def batches():
        i = 0
        while True:
            rows = [ds[(i + j) % len(ds)] for j in range(cfg.batch_size)]
            i += cfg.batch_size
            yield rows

    # ---- helpers
    def score_view(prompt_ids_list, comp_ids_list, use_adapter):
        """Forward [prompt+completion] sequences; return per-example completion logits.

        Left-pads to the batch max; RoPE is shift-invariant so arange positions are fine.
        Returns list of [C_i, V] logit tensors (positions predicting each completion token).
        """
        seqs = [p + c for p, c in zip(prompt_ids_list, comp_ids_list)]
        L = max(len(s) for s in seqs)
        pad = tok.pad_token_id
        input_ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        attn = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            input_ids[r, L - len(s):] = torch.tensor(s)
            attn[r, L - len(s):] = 1
        input_ids, attn = input_ids.to(device), attn.to(device)
        if use_adapter:
            out = model(input_ids=input_ids, attention_mask=attn).logits
        else:
            with model.disable_adapter(), torch.inference_mode():
                out = model(input_ids=input_ids, attention_mask=attn).logits
        picked = []
        for r, (p, c) in enumerate(zip(prompt_ids_list, comp_ids_list)):
            n = len(p) + len(c)
            start = L - n + len(p) - 1          # position predicting first completion token
            # Clone the selected range so prompt logits can be released before
            # the next view is scored. This lowers the peak live activation set.
            picked.append(out[r, start:start + len(c)].clone())
        return picked

    generation_pool = concurrent.futures.ThreadPoolExecutor(max_workers=generation_gpus)

    def generate(prompts, lora_req, prompt_lengths):
        def run(job):
            gpu, indexed_batch = job
            indices, batch = zip(*indexed_batch)
            outputs = llms[gpu].generate(
                list(batch), sampling, lora_request=lora_req, use_tqdm=False)
            return indices, outputs

        shards = balanced_prompt_shards(prompts, generation_gpus, prompt_lengths)
        results = generation_pool.map(run, enumerate(shards))
        outputs = [None] * len(prompts)
        for indices, batch in results:
            for index, output in zip(indices, batch):
                outputs[index] = output
        return outputs

    ptable = dataclasses.asdict(cfg)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(ptable, f, indent=2)

    gen = batches()
    adapter_dir = None
    t0 = time.time()
    for step in range(1, cfg.max_steps + 1):
        rows = next(gen)
        s_prompts = [student_prompt(tok, r["problem"], cfg.student_thinking) for r in rows]
        t_prompts = [teacher_prompt(tok, r["problem"], r["solution"], cfg.teacher_thinking) for r in rows]
        s_prompt_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in s_prompts]

        # 1) on-policy rollouts from the current student
        lora_req = LoRARequest("student", step, adapter_dir) if adapter_dir else None
        outs = generate(s_prompts, lora_req, [len(ids) for ids in s_prompt_ids])
        comp_ids = [list(o.outputs[0].token_ids) for o in outs]

        # drop degenerate empty rollouts
        keep = [i for i, c in enumerate(comp_ids) if len(c) > 0]
        s_ids = [s_prompt_ids[i] for i in keep]
        t_ids = [tok(t_prompts[i], add_special_tokens=False)["input_ids"][-cfg.max_prompt_len:] for i in keep]
        comp_ids = [comp_ids[i] for i in keep]

        # 2+3) dual scoring + loss, micro-batched; token-mean per sequence, mean over batch
        opt.zero_grad(set_to_none=True)
        total_loss, n_seq = torch.zeros((), device=device), len(comp_ids)
        mb = cfg.micro_batch_size
        for lo in range(0, n_seq, mb):
            hi = min(lo + mb, n_seq)
            t_logits = score_view(t_ids[lo:hi], comp_ids[lo:hi], use_adapter=False)
            s_logits = score_view(s_ids[lo:hi], comp_ids[lo:hi], use_adapter=True)
            mb_loss = 0.0
            for sl, tl in zip(s_logits, t_logits):
                per_pos = []
                for c0 in range(0, sl.shape[0], cfg.logit_chunk):
                    per_pos.append(jsd_loss(sl[c0:c0 + cfg.logit_chunk],
                                            tl[c0:c0 + cfg.logit_chunk],
                                            cfg.beta, cfg.token_clip, cfg.temperature,
                                            cfg.distill_top_k))
                per_pos = torch.cat(per_pos)
                mb_loss = mb_loss + per_pos.mean() / n_seq
            mb_loss.backward()
            total_loss = total_loss + mb_loss.detach()
            del s_logits, t_logits
        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
        opt.step()

        # 4) publish new adapter to vLLM so the next rollouts are on-policy
        adapter_dir = os.path.abspath(os.path.join(cfg.out_dir, f"adapter_step{step}"))
        model.save_pretrained(adapter_dir)
        prev = os.path.join(cfg.out_dir, f"adapter_step{step - 1}")
        if step - 1 not in range(0, cfg.max_steps + 1, cfg.save_every) and os.path.isdir(prev):
            import shutil
            shutil.rmtree(prev)  # keep disk tidy; save_every checkpoints survive

        if step % cfg.log_every == 0:
            loss_value, gnorm_value = float(total_loss), float(gnorm)
            toks = sum(len(c) for c in comp_ids)
            msg = (f"step {step:4d} | loss {loss_value:.4f} | gnorm {gnorm_value:.3f} "
                   f"| rollout_toks {toks} | {time.time() - t0:.1f}s")
            print(msg, flush=True)
            if run:
                run.log({"loss": loss_value, "grad_norm": gnorm_value,
                         "rollout_tokens": toks, "step": step})
            t0 = time.time()

    generation_pool.shutdown(wait=True)
    print(f"done. final adapter: {adapter_dir}")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
