"""
nanodistil evals: AIME24 / AIME25 / HMMT-Feb-25 / MATH-500 with vLLM + math-verify.

The metric to climb is AIME25 avg@8 (thinking on), matching arXiv:2601.18734.
MATH-500 with --limit and a small token budget makes a fast smoke signal.

  python evals.py --bench=aime25 --n=8
  python evals.py --bench=aime25 --n=8 --adapter=out/adapter_step100
  python evals.py --bench=math500 --n=1 --limit=100 --max_new_tokens=4096 --thinking=false
"""

import argparse
import json
import os
import time

BENCHES = {
    "aime25":  ("math-ai/aime25", "test", "problem", "answer"),
    "aime24":  ("math-ai/aime24", "test", "problem", None),  # gold inside 'solution' \boxed{}
    "hmmt25":  ("MathArena/hmmt_feb_2025", "train", "problem", "answer"),
    "math500": ("HuggingFaceH4/MATH-500", "test", "problem", "answer"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", choices=BENCHES, default="aime25")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--adapter", default="")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=38912)  # paper protocol; fits 40960 ctx
    p.add_argument("--thinking", type=lambda s: s.lower() in ("1", "true", "yes"), default=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_frac", type=float, default=0.85)
    p.add_argument("--out", default="out/evals")
    args = p.parse_args()

    from datasets import load_dataset
    from math_verify import parse, verify
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    repo, split, q_col, a_col = BENCHES[args.bench]
    ds = load_dataset(repo, split=split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts, golds = [], []
    for row in ds:
        msg = (f"Problem: {row[q_col]}\n\nPlease reason step by step, "
               f"and put your final answer within \\boxed{{}}.")
        prompts.append(tok.apply_chat_template(
            [{"role": "user", "content": msg}], tokenize=False,
            add_generation_prompt=True, enable_thinking=args.thinking))
        gold = row[a_col] if a_col else row["solution"]
        golds.append(parse(f"\\boxed{{{gold}}}" if a_col else str(gold)))

    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_frac, dtype="bfloat16",
              max_model_len=min(args.max_new_tokens + 2048, 40960), seed=args.seed,
              enable_lora=bool(args.adapter), max_lora_rank=64)
    sampling = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                              max_tokens=args.max_new_tokens, seed=args.seed)
    lora_req = LoRARequest("adapter", 1, os.path.abspath(args.adapter)) if args.adapter else None

    t0 = time.time()
    outs = llm.generate(prompts, sampling, lora_request=lora_req)

    per_problem, correct_total, sample_total, truncated = [], 0, 0, 0
    for gold, out in zip(golds, outs):
        ok = 0
        for cand in out.outputs:
            truncated += int(cand.finish_reason == "length")
            try:
                ok += int(verify(gold, parse(cand.text)))
            except Exception:
                pass
        per_problem.append(ok / len(out.outputs))
        correct_total += ok
        sample_total += len(out.outputs)

    acc = correct_total / max(sample_total, 1)
    name = f"{args.bench}_avg@{args.n}" + (f"_{os.path.basename(args.adapter)}" if args.adapter else "_base")
    result = {
        "bench": args.bench, "model": args.model, "adapter": args.adapter or None,
        "n": args.n, "temperature": args.temperature, "thinking": args.thinking,
        "max_new_tokens": args.max_new_tokens, "num_problems": len(golds),
        f"avg@{args.n}": acc, "per_problem": per_problem,
        "truncated_frac": truncated / max(sample_total, 1),
        "wall_s": round(time.time() - t0, 1),
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{name}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n{args.bench} avg@{args.n} = {acc:.4f}  (truncated {truncated}/{sample_total}, "
          f"{len(golds)} problems, {time.time() - t0:.0f}s) -> {path}")


if __name__ == "__main__":
    main()
