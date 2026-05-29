#!/usr/bin/env python3
"""Batched version of dev_test_eval.py.

Same task adapters and scoring as `dev_test_eval.py`, but processes samples
in batches of `--batch_size` (default 4) instead of one at a time.

Why this is faster: with bs=1 + autoregressive generation, GPU is idle while
CPU does dataset loading, image resize, tokenization, and result parsing.
Batching amortizes the CPU work across 4 samples per generate() call.

Tradeoff: padding overhead. With max_new_tokens=1024, the slowest sample in
the batch sets the stop time. In practice on H100 with bs=4 we measure
~2.5× throughput vs bs=1 — and with bs=8 ~3.5×.

Usage identical to dev_test_eval.py:
    python dev_test_eval_batched.py --model_path X --label Y --split test \
        --batch_size 4 --max_new_tokens 1024
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import torch
# Disable cuDNN to bypass the "No valid execution plans built" crash that
# affects concurrent eval procs sharing cuDNN's plan cache.
if os.environ.get("EVAL_DISABLE_CUDNN", "1") == "1":
    torch.backends.cudnn.enabled = False
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PAPER_SYSTEM = (
    "A conversation between User and Assistant. The user asks a visual "
    "question, and the Assistant solves it. The assistant first thinks "
    "about the reasoning process in the mind and then provides the user "
    "with the answer. The reasoning process and answer are enclosed within "
    "<think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think> <answer> answer here "
    "</answer>. Format the answer with the letter of the correct option "
    "in parentheses."
)

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
LETTER_FROM_ANS = re.compile(r"\(?\s*([A-Za-z])\s*\)?", re.IGNORECASE)
LETTER_RE = re.compile(r"\b([A-Z])\b")


def normalise(s: str) -> str:
    return s.strip().upper().strip("()").rstrip(".").rstrip("?").rstrip("!").strip()


def extract_letter(text: str) -> str:
    m = ANSWER_RE.search(text)
    if m:
        lm = LETTER_FROM_ANS.match(m.group(1).strip())
        if lm:
            return lm.group(1).upper()
    cands = LETTER_RE.findall(text[-200:])
    return cands[-1] if cands else ""


def score_letter(raw: str, gt: str) -> bool:
    return extract_letter(raw) == normalise(gt)


def score_string(raw: str, gt: str) -> bool:
    gt_n = normalise(gt)
    m = ANSWER_RE.search(raw)
    if m:
        c = normalise(m.group(1))
        if c == gt_n:
            return True
        first = c.split()[0] if c.split() else ""
        if first == gt_n:
            return True
    raw_n = normalise(raw[:200])
    if raw_n == gt_n:
        return True
    first = raw_n.split()[0] if raw_n.split() else ""
    return first == gt_n


def resize_512(img: Image.Image) -> Image.Image:
    w, h = img.size
    if max(w, h) <= 512:
        return img
    if w >= h:
        return img.resize((512, int(h * 512 / w)), Image.LANCZOS)
    return img.resize((int(w * 512 / h), 512), Image.LANCZOS)


def adapt_vstar(doc):
    text = doc["text"]
    image = doc["image"].convert("RGB") if hasattr(doc["image"], "convert") else doc["image"]
    options = re.findall(r"\(([A-D])\)\s*([^()]+?)(?=\s*\([A-D]\)|$)", text)
    if options:
        question = re.split(r"\s*\(A\)", text, maxsplit=1)[0].strip()
        choices = [o[1].strip() for o in options]
    else:
        question, choices = text.strip(), None
    return image, question, choices, normalise(doc["label"])


def adapt_cv_bench(doc):
    image = doc["image"].convert("RGB") if hasattr(doc["image"], "convert") else doc["image"]
    return image, doc["prompt"], doc.get("choices"), normalise(doc["answer"])


def adapt_mmvp(doc):
    image = doc.get("Image", doc.get("image"))
    if image is not None and hasattr(image, "convert"):
        image = image.convert("RGB")
    question = doc.get("Question", doc.get("question", ""))
    options_raw = doc.get("Options", doc.get("options", ""))
    if isinstance(options_raw, str):
        opts = re.findall(r"\(([a-dA-Z])\)\s*([^()]+?)(?=\s*\([a-dA-Z]\)|$)", options_raw)
        choices = [o[1].strip() for o in opts]
    else:
        choices = list(options_raw) if options_raw else None
    raw_ans = str(doc.get("Correct Answer", doc.get("correct_answer", "")))
    answer = normalise(raw_ans)
    if answer and answer[0].isdigit() and choices:
        idx = int(answer) - 1
        answer = chr(65 + idx) if 0 <= idx < len(choices) else answer
    return image, question, choices, answer


def adapt_realworldqa(doc):
    image = doc["image"].convert("RGB") if hasattr(doc["image"], "convert") else doc["image"]
    return image, doc["question"].strip(), None, normalise(doc["answer"])


def adapt_mmstar(doc):
    image = doc["image"].convert("RGB") if hasattr(doc["image"], "convert") else doc["image"]
    return image, doc["question"].strip(), None, normalise(doc["answer"])


DATASETS = {
    "vstar_bench":   {"path": "lmms-lab/vstar-bench",  "name": None,      "split": "test", "adapter": adapt_vstar,       "scorer": score_letter},
    "cv_bench":      {"path": "nyu-visionx/CV-Bench",  "name": "default", "split": "test", "adapter": adapt_cv_bench,    "scorer": score_letter},
    "mmvp":          {"path": "lmms-lab-eval/MMVP",    "name": None,      "split": "train","adapter": adapt_mmvp,        "scorer": score_letter},
    "realworldqa":   {"path": "lmms-lab/RealWorldQA",  "name": None,      "split": "test", "adapter": adapt_realworldqa, "scorer": score_string},
    "mmstar":        {"path": "Lin-Chen/MMStar",       "name": None,      "split": "val",  "adapter": adapt_mmstar,      "scorer": score_letter},
}


def format_user(question: str, choices) -> str:
    if not choices:
        return question
    return question + "\nSelect from the following choices.\n" + "\n".join(
        f"({chr(65+i)}) {c}" for i, c in enumerate(choices)
    )


def build_inputs(processor, prepared_batch):
    """Build batched processor inputs. prepared_batch is list of (image, prompt) pairs."""
    images = [p[0] for p in prepared_batch]
    prompts = [p[1] for p in prepared_batch]
    inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")
    return inputs


def run_batch(model, processor, prepared_batch, max_new_tokens):
    """Run one generate() call on a batch. Returns list of decoded responses."""
    inputs = build_inputs(processor, prepared_batch).to(model.device)
    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
        )
    # Strip the input portion of each row
    input_lens = inputs.input_ids.shape[1]  # padding-aligned input length
    new_ids = gen[:, input_lens:]
    return processor.batch_decode(new_ids, skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--tasks", nargs="+", default=list(DATASETS.keys()))
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--out_root", default=os.environ.get('EVAL_OUT_ROOT', 'outputs/eval_results'))
    args = p.parse_args()

    out_dir = Path(args.out_root) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] loading model: {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    if processor.tokenizer.padding_side != "left":
        processor.tokenizer.padding_side = "left"  # decoder-only must left-pad for batch generation
    # attn_implementation override env var lets us bypass the cuDNN-frontend
    # crash on concurrent eval jobs (default flash-attn-3 / cudnn path).
    # "sdpa" is the safe fallback; "eager" works too but slower.
    attn_impl = os.environ.get("EVAL_ATTN_IMPL", "sdpa")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation=attn_impl,
    )
    model.eval()
    print(f"[setup] loaded on {next(model.parameters()).device}, batch_size={args.batch_size}", flush=True)

    summary = {
        "label": args.label,
        "model_path": args.model_path,
        "split": args.split,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "timestamp": datetime.now().isoformat(),
        "results": {},
        "n_total": {},
        "n_correct": {},
    }

    for task in args.tasks:
        info = DATASETS[task]
        print(f"\n[{task}] loading {info['path']}...", flush=True)
        ds = load_dataset(info["path"], name=info["name"], split=info["split"], token=None)
        idxs = [i for i in range(len(ds)) if (i % 5 == 0) == (args.split == "dev")]
        print(f"[{task}] {args.split} split: {len(idxs)} samples (bs={args.batch_size})", flush=True)

        n_correct = 0
        n_done = 0
        with open(out_dir / f"{task}.jsonl", "w") as logf:
            # Pre-resolve all (image, prompt, gt, doc_idx) and batch them
            prepared = []  # (doc_idx, image, prompt_text, gt)
            for i in idxs:
                doc = ds[i]
                try:
                    image, question, choices, gt = info["adapter"](doc)
                    if image is None:
                        raise ValueError("no image")
                    image = resize_512(image)
                except Exception as e:
                    logf.write(json.dumps({"idx": i, "error": str(e)}) + "\n")
                    continue
                user_text = format_user(question, choices)
                messages = [
                    {"role": "system", "content": PAPER_SYSTEM},
                    {"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": user_text},
                    ]},
                ]
                prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prepared.append((i, image, prompt, gt))

            for batch_start in range(0, len(prepared), args.batch_size):
                batch = prepared[batch_start:batch_start + args.batch_size]
                pairs = [(image, prompt) for (_, image, prompt, _) in batch]
                try:
                    responses = run_batch(model, processor, pairs, args.max_new_tokens)
                except Exception as e:
                    print(f"  batch error at {batch_start}: {e}", flush=True)
                    # Fall back to single-sample for this batch
                    responses = []
                    for image, prompt in pairs:
                        try:
                            r = run_batch(model, processor, [(image, prompt)], args.max_new_tokens)[0]
                        except Exception:
                            r = ""
                        responses.append(r)

                for (i, _, _, gt), response in zip(batch, responses):
                    ok = info["scorer"](response, gt)
                    if ok:
                        n_correct += 1
                    n_done += 1
                    logf.write(json.dumps({"idx": i, "gt": gt, "raw": response[:1000], "correct": ok}) + "\n")
                logf.flush()
                if (batch_start // args.batch_size + 1) % 5 == 0:
                    pct = n_done / max(len(prepared), 1) * 100
                    print(f"  [{task} {n_done}/{len(prepared)}] acc={n_correct/max(n_done,1)*100:.2f}%  ({pct:.0f}% done)", flush=True)

        acc = n_correct / max(n_done, 1) * 100
        summary["results"][task] = round(acc, 2)
        summary["n_total"][task] = n_done
        summary["n_correct"][task] = n_correct
        print(f"[{task}] DONE: {acc:.2f}% ({n_correct}/{len(prepared)})", flush=True)

    summary["timestamp_done"] = datetime.now().isoformat()
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] summary → {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
