#!/usr/bin/env python3
"""vLLM-backed eval — drop-in replacement for dev_test_eval_batched.py.

Why: the transformers/HF batched eval path measures GPU utilisation at ~22-30 %
on H100 (CPU-bound preprocessing + tokenisation + small batches). vLLM's
PagedAttention + continuous batching gives us 70-90 % GPU util on the same
workload with no accuracy change.

Identical interface to dev_test_eval_batched.py:
    python dev_test_eval_vllm.py --model_path X --label Y --split test \
        [--tasks vstar_bench cv_bench mmvp realworldqa mmstar] \
        [--batch_size 16] [--max_new_tokens 1024] [--out_root ...]

Writes the same JSONL per-task ({idx,gt,raw,correct}) and the same
summary.json so the downstream aggregator works unchanged.

Tensor parallel: set via env CUDA_VISIBLE_DEVICES (vLLM auto-picks TP =
number of visible GPUs) or override with --tensor-parallel-size.
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

# Reuse the dataset adapters + scorers + DATASETS dict from the HF script
# so the two paths stay in sync.
SELF_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF_DIR))
from eval_hf import (
    DATASETS,
    PAPER_SYSTEM,
    format_user,
    resize_512,
)

# Local copies of the small helpers we need (avoid importing model from HF).
from datasets import load_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--tasks", nargs="+", default=list(DATASETS.keys()))
    p.add_argument("--batch_size", type=int, default=16,
                   help="vLLM internal batching is dynamic; this only controls "
                        "how many conversations we hand to llm.chat() at once.")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--out_root", required=True)
    p.add_argument("--tensor-parallel-size", type=int,
                   default=int(os.environ.get("EVAL_VLLM_TP", "0")),
                   help="0 = auto (= number of visible CUDA devices)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=8192)
    args = p.parse_args()

    out_dir = Path(args.out_root) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    # Resolve TP size
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    n_visible = len([x for x in visible.split(",") if x.strip() != ""]) if visible else 1
    tp = args.tensor_parallel_size if args.tensor_parallel_size > 0 else max(1, n_visible)

    print(f"[setup] vLLM init: model={args.model_path} tp={tp} "
          f"gpu_mem_util={args.gpu_memory_utilization} max_model_len={args.max_model_len}",
          flush=True)
    from vllm import LLM, SamplingParams  # noqa: E402
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        enforce_eager=True,
        tensor_parallel_size=tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": 1},
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
    )

    summary = {
        "label": args.label,
        "model_path": args.model_path,
        "split": args.split,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "backend": "vllm",
        "tensor_parallel_size": tp,
        "timestamp": datetime.now().isoformat(),
        "results": {},
        "n_total": {},
        "n_correct": {},
    }

    for task in args.tasks:
        info = DATASETS[task]
        print(f"\n[{task}] loading {info['path']}...", flush=True)
        ds = load_dataset(info["path"], name=info["name"], split=info["split"], token=True)
        idxs = [i for i in range(len(ds)) if (i % 5 == 0) == (args.split == "dev")]
        print(f"[{task}] {args.split} split: {len(idxs)} samples", flush=True)

        # Build all conversations up front (vLLM handles batching internally).
        prepared = []  # list of (doc_idx, conversation, gt)
        for i in idxs:
            doc = ds[i]
            try:
                image, question, choices, gt = info["adapter"](doc)
                if image is None:
                    raise ValueError("no image")
                image = resize_512(image)
            except Exception as e:
                with open(out_dir / f"{task}.jsonl", "a") as logf:
                    logf.write(json.dumps({"idx": i, "error": str(e)}) + "\n")
                continue
            user_text = format_user(question, choices)
            conversation = [
                {"role": "system", "content": PAPER_SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_pil", "image_pil": image},
                    {"type": "text",  "text": user_text},
                ]},
            ]
            prepared.append((i, conversation, gt))

        n_total = len(prepared)
        n_correct = 0
        n_done = 0
        with open(out_dir / f"{task}.jsonl", "w") as logf:
            for batch_start in range(0, n_total, args.batch_size):
                batch = prepared[batch_start:batch_start + args.batch_size]
                conversations = [c for (_, c, _) in batch]
                try:
                    outputs = llm.chat(conversations, sampling_params=sampling)
                except Exception as e:
                    print(f"  batch error at {batch_start}: {e}", flush=True)
                    # Skip this batch
                    for (i, _, gt) in batch:
                        logf.write(json.dumps({"idx": i, "gt": gt, "raw": "",
                                              "correct": False, "error": str(e)[:200]}) + "\n")
                        n_done += 1
                    logf.flush()
                    continue

                for (i, _, gt), out in zip(batch, outputs):
                    response = out.outputs[0].text if out.outputs else ""
                    ok = info["scorer"](response, gt)
                    if ok:
                        n_correct += 1
                    n_done += 1
                    logf.write(json.dumps({"idx": i, "gt": gt, "raw": response[:1000],
                                          "correct": ok}) + "\n")
                logf.flush()
                if (batch_start // args.batch_size + 1) % 5 == 0:
                    pct = n_done / max(n_total, 1) * 100
                    print(f"  [{task} {n_done}/{n_total}] acc={n_correct/max(n_done,1)*100:.2f}%  "
                          f"({pct:.0f}% done)", flush=True)

        acc = n_correct / max(n_total, 1) * 100
        summary["results"][task] = round(acc, 2)
        summary["n_total"][task] = n_total
        summary["n_correct"][task] = n_correct
        print(f"[{task}] DONE: {acc:.2f}% ({n_correct}/{n_total})", flush=True)

    summary["timestamp_done"] = datetime.now().isoformat()
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] summary → {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
