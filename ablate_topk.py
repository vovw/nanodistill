"""Run independent distillation top-k ablations across local GPUs.

Example:
  python ablate_topk.py --top-ks 0,4,16,64,256 --gpus 0,1,2,3,4 \
      --max-steps 20 -- --batch_size=16 --max_new_tokens=256
"""

import argparse
import os
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-ks", default="0,1,4,16,64,256,1024")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--out-root", default="out/topk_ablation")
    args, train_args = parser.parse_known_args()
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]

    top_ks = [int(value) for value in args.top_ks.split(",")]
    gpus = [value.strip() for value in args.gpus.split(",")]
    if any(value < 0 for value in top_ks):
        parser.error("--top-ks values must be nonnegative")
    if len(top_ks) > len(gpus):
        parser.error("provide at least one GPU per top-k value")

    os.makedirs(args.out_root, exist_ok=True)
    jobs = []
    for top_k, gpu in zip(top_ks, gpus):
        name = "full" if top_k == 0 else f"k{top_k}"
        out_dir = os.path.join(args.out_root, name)
        log_path = os.path.join(args.out_root, f"{name}.log")
        command = [
            sys.executable,
            "train.py",
            f"--distill_top_k={top_k}",
            f"--max_steps={args.max_steps}",
            f"--out_dir={out_dir}",
            *train_args,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["WANDB_RUN_GROUP"] = os.path.basename(args.out_root)
        env["WANDB_NAME"] = name
        log = open(log_path, "w")
        process = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT)
        jobs.append((name, process, log, log_path))
        print(f"started {name:>5} on GPU {gpu}: {' '.join(command)}")

    failed = []
    while jobs:
        active = []
        for name, process, log, log_path in jobs:
            returncode = process.poll()
            if returncode is None:
                active.append((name, process, log, log_path))
                continue
            log.close()
            print(f"finished {name:>5} with exit code {returncode}: {log_path}")
            if returncode:
                failed.append((name, returncode, log_path))
        jobs = active
        if jobs:
            time.sleep(5)

    if failed:
        for name, returncode, log_path in failed:
            print(f"FAILED {name} ({returncode}): {log_path}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
