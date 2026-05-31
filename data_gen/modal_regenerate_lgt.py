#!/usr/bin/env python3
"""Regenerate LGT traces on Modal with bbox/OCR/color evidence.

This is the no-qtype Stage-2 regeneration driver. It keeps the original LGT
image, MCQ, and recovered gold answer fixed, then asks Qwen2.5-VL to produce a
fresh `<think>...</think><answer>(X)</answer>` trace conditioned on a selected
evidence policy.

Expected Modal volume layout:
  /mnt/data/LongPerceptualThought/docci/images/train_00000.jpg
  /mnt/data/grounded-vqa-sft/normalized/lgt_sft_30k_train.normalized.json
  /mnt/data/grounded-vqa-sft/evidence/lgt_evidence_index.jsonl

Example smoke run:
  modal run data_gen/modal_regenerate_lgt.py --split train --limit 20
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import modal


APP_NAME = "lgt-trace-regeneration"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

DATA_MOUNT = Path("/mnt/data")
CACHE_MOUNT = Path("/cache")
PROJECT_DIR = DATA_MOUNT / "grounded-vqa-sft"
NORMALIZED_DIR = PROJECT_DIR / "normalized"
EVIDENCE_INDEX = PROJECT_DIR / "evidence" / "lgt_evidence_index.jsonl"
DOCCI_IMAGE_DIR = DATA_MOUNT / "LongPerceptualThought" / "docci" / "images"
OUTPUT_DIR = PROJECT_DIR / "stage2_regen"

data_volume = modal.Volume.from_name("cs231n-data")
cache_volume = modal.Volume.from_name("cs231n-hf-cache")
huggingface_secret = modal.Secret.from_name("huggingface")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "accelerate>=0.28.0",
        "pillow>=10.0.0",
        "safetensors>=0.4.0",
        "sentencepiece>=0.2.0",
        "torch>=2.3.0",
        "transformers>=4.52.0",
    )
    .env(
        {
            "HF_HOME": str(CACHE_MOUNT / "huggingface"),
            "TRANSFORMERS_CACHE": str(CACHE_MOUNT / "huggingface" / "transformers"),
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
        }
    )
)

app = modal.App(APP_NAME, image=image)

ANSWER_RE = re.compile(r"<answer>\s*\(?([A-D])\)?\.?\s*</answer>", re.IGNORECASE)

BASE_SYSTEM = (
    "You are generating supervised fine-tuning data for a visual multiple-choice "
    "question-answering model. Produce a concise but faithful reasoning trace. "
    "Use the supplied visual evidence when helpful. The final answer must match "
    "the provided correct option exactly."
)


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return json.load(handle)


def load_evidence_index(path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            index[record["image_id"]] = record
    return index


def extract_user_text(example: dict[str, Any]) -> str:
    for message in example.get("messages") or []:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.replace("<image>", "").strip()
        if isinstance(content, list):
            parts = [part.get("text", "") for part in content if isinstance(part, dict)]
            return "\n".join(parts).replace("<image>", "").strip()
    return ""


def extract_answer_letter(example: dict[str, Any]) -> str:
    for message in example.get("messages") or []:
        if message.get("role") != "assistant":
            continue
        content = message.get("content") or ""
        match = ANSWER_RE.search(content)
        if match:
            return match.group(1).upper()
    metadata_answer = (example.get("metadata") or {}).get("normalized_answer")
    if metadata_answer in {"A", "B", "C", "D"}:
        return metadata_answer
    raise ValueError("example has no normalized answer")


def clean_box(box: list[Any] | None) -> list[int] | None:
    if not isinstance(box, list) or len(box) != 4:
        return None
    try:
        return [int(round(float(value))) for value in box]
    except (TypeError, ValueError):
        return None


def color_line(obj: dict[str, Any]) -> str:
    color = obj.get("color_stats") or {}
    if not color:
        return ""
    bits = []
    if color.get("inner_dominant_hex"):
        bits.append(f"inner={color['inner_dominant_hex']}")
    if color.get("dominant_hex"):
        bits.append(f"dominant={color['dominant_hex']}")
    top_colors = color.get("inner_top_colors") or color.get("top_colors") or []
    if top_colors:
        palette = ", ".join(
            f"{entry.get('hex')}:{entry.get('fraction'):.2f}"
            for entry in top_colors[:3]
            if isinstance(entry, dict) and isinstance(entry.get("fraction"), (int, float))
        )
        if palette:
            bits.append(f"palette=[{palette}]")
    return "; ".join(bits)


def format_objects(
    objects: list[dict[str, Any]],
    *,
    max_objects: int,
    include_color: bool,
) -> tuple[str, list[dict[str, Any]]]:
    selected = objects[:max_objects]
    lines = []
    used = []
    for idx, obj in enumerate(selected, 1):
        box = clean_box(obj.get("bbox_original"))
        if box is None:
            continue
        label = obj.get("label") or "object"
        line = f"{idx}. {label}: bbox={box}"
        if include_color:
            colors = color_line(obj)
            if colors:
                line += f"; colors: {colors}"
        lines.append(line)
        used.append({"source": obj.get("source"), "label": label, "bbox": box, "color_stats": obj.get("color_stats")})
    return "\n".join(lines), used


def format_ocr(regions: list[dict[str, Any]], *, max_ocr: int, min_confidence: float) -> tuple[str, list[dict[str, Any]]]:
    lines = []
    used = []
    for region in regions:
        confidence = region.get("confidence")
        if not isinstance(confidence, (int, float)) or confidence < min_confidence:
            continue
        box = clean_box(region.get("bbox_original"))
        text = (region.get("text") or "").strip()
        if not text or box is None:
            continue
        lines.append(f"{len(lines) + 1}. {text!r}: bbox={box}; confidence={confidence:.2f}")
        used.append({"source": "easyocr", "text": text, "bbox": box, "confidence": float(confidence)})
        if len(lines) >= max_ocr:
            break
    return "\n".join(lines), used


def build_evidence_block(
    evidence: dict[str, Any],
    *,
    policy: str,
    max_boxes: int,
    max_ocr: int,
    ocr_min_confidence: float,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    policy_parts = set(policy.split("_"))
    include_color = "color" in policy_parts
    include_ocr = "ocr" in policy_parts

    if "florence" in policy_parts and "qwen" not in policy_parts:
        objects = evidence.get("florence_objects") or []
        source_name = "Florence-2 objects"
    elif "union" in policy_parts:
        objects = (evidence.get("qwen_objects") or []) + (evidence.get("florence_objects") or [])
        source_name = "Qwen + Florence objects"
    else:
        objects = evidence.get("qwen_objects") or []
        source_name = "Qwen objects"

    object_text, used_objects = format_objects(objects, max_objects=max_boxes, include_color=include_color)
    ocr_text, used_ocr = ("", [])
    if include_ocr:
        ocr_text, used_ocr = format_ocr(
            evidence.get("ocr_regions") or [],
            max_ocr=max_ocr,
            min_confidence=ocr_min_confidence,
        )

    blocks = [f"{source_name}:"]
    blocks.append(object_text or "(none)")
    if include_ocr:
        blocks.extend(["", "OCR text regions:", ocr_text or "(none above confidence threshold)"])
    return "\n".join(blocks), used_objects, used_ocr


def build_prompt(question_text: str, answer_letter: str, evidence_text: str) -> str:
    return (
        f"{question_text}\n\n"
        f"Correct answer: ({answer_letter})\n\n"
        "Additional visual evidence:\n"
        f"{evidence_text}\n\n"
        "Regenerate the assistant response in this exact format:\n"
        "<think>\n"
        "A concise reasoning trace grounded in the image and the supplied evidence.\n"
        "</think>\n"
        f"<answer>({answer_letter})</answer>\n\n"
        "Rules:\n"
        "- Keep the answer fixed to the provided correct option.\n"
        "- Do not mention that the correct answer was provided.\n"
        "- Do not invent object boxes or OCR text not listed above.\n"
        "- Use bbox coordinates only when they are relevant."
    )


def canonicalize_response(raw: str, answer_letter: str) -> str:
    think_match = re.search(r"<think>(.*?)</think>", raw or "", re.IGNORECASE | re.DOTALL)
    if think_match:
        think = think_match.group(1).strip()
    else:
        answer_start = re.search(r"<answer>", raw or "", re.IGNORECASE)
        think = (raw[: answer_start.start()] if answer_start else raw).strip()
    if not think:
        think = "The image evidence supports the selected option."
    return f"<think>\n{think}\n</think>\n<answer>({answer_letter})</answer>"


@app.function(
    gpu="A100-80GB",
    timeout=60 * 60 * 12,
    volumes={str(DATA_MOUNT): data_volume, str(CACHE_MOUNT): cache_volume},
    secrets=[huggingface_secret],
)
def regenerate_split(
    split: str,
    policy: str = "qwen_color_ocr",
    limit: int = 20,
    start: int = 0,
    max_boxes: int = 8,
    max_ocr: int = 5,
    ocr_min_confidence: float = 0.5,
    batch_size: int = 2,
    output_name: str | None = None,
) -> dict[str, Any]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    input_path = NORMALIZED_DIR / f"lgt_sft_30k_{split}.normalized.json"
    examples = load_json(input_path)
    if start < 0:
        raise ValueError("start must be non-negative")
    end = len(examples) if limit <= 0 else min(len(examples), start + limit)
    examples = examples[start:end]
    evidence_index = load_evidence_index(EVIDENCE_INDEX)

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    if processor.tokenizer.padding_side != "left":
        processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_name is None:
        output_name = f"stage2_regen_{split}_{policy}_start{start}_n{len(examples)}.jsonl"
    output_path = OUTPUT_DIR / output_name

    written = 0
    failures = []
    with output_path.open("w") as handle:
        for batch_start in range(0, len(examples), batch_size):
            batch = examples[batch_start : batch_start + batch_size]
            prepared = []
            records = []
            for local_idx, example in enumerate(batch):
                global_idx = start + batch_start + local_idx
                metadata = example.get("metadata") or {}
                image_id = metadata.get("image_id") or Path((example.get("images") or [""])[0]).stem
                evidence = evidence_index.get(image_id)
                image_path = DOCCI_IMAGE_DIR / f"{image_id}.jpg"
                try:
                    if evidence is None:
                        raise ValueError(f"missing evidence for {image_id}")
                    if not image_path.exists():
                        raise ValueError(f"missing image {image_path}")
                    answer_letter = extract_answer_letter(example)
                    question_text = extract_user_text(example)
                    evidence_text, detections_used, ocr_used = build_evidence_block(
                        evidence,
                        policy=policy,
                        max_boxes=max_boxes,
                        max_ocr=max_ocr,
                        ocr_min_confidence=ocr_min_confidence,
                    )
                    prompt = build_prompt(question_text, answer_letter, evidence_text)
                    image_obj = Image.open(image_path).convert("RGB")
                    messages = [
                        {"role": "system", "content": BASE_SYSTEM},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image_obj},
                                {"type": "text", "text": prompt},
                            ],
                        },
                    ]
                    chat_prompt = processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    prepared.append((image_obj, chat_prompt))
                    records.append(
                        {
                            "idx": global_idx,
                            "mcq_unique_id": metadata.get("mcq_unique_id"),
                            "image_id": image_id,
                            "image_path": str(image_path),
                            "answer_letter": answer_letter,
                            "evidence_policy": policy,
                            "detections_used": detections_used,
                            "ocr_used": ocr_used,
                        }
                    )
                except Exception as exc:
                    failures.append({"idx": global_idx, "error": str(exc)})

            if not prepared:
                continue
            images = [item[0] for item in prepared]
            prompts = [item[1] for item in prepared]
            inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
                )
            new_tokens = generated[:, inputs.input_ids.shape[1] :]
            responses = processor.batch_decode(new_tokens, skip_special_tokens=True)
            for record, response in zip(records, responses):
                record["raw_model_output"] = response
                record["raw_trace"] = canonicalize_response(response, record["answer_letter"])
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            handle.flush()

    data_volume.commit()
    return {
        "split": split,
        "policy": policy,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "start": start,
        "requested": limit,
        "written": written,
        "failures": failures[:20],
        "n_failures": len(failures),
    }


@app.local_entrypoint()
def main(
    split: str = "train",
    policy: str = "qwen_color_ocr",
    limit: int = 20,
    start: int = 0,
    max_boxes: int = 8,
    max_ocr: int = 5,
    ocr_min_confidence: float = 0.5,
    batch_size: int = 2,
    output_name: str | None = None,
) -> None:
    result = regenerate_split.remote(
        split=split,
        policy=policy,
        limit=limit,
        start=start,
        max_boxes=max_boxes,
        max_ocr=max_ocr,
        ocr_min_confidence=ocr_min_confidence,
        batch_size=batch_size,
        output_name=output_name,
    )
    print(json.dumps(result, indent=2))
