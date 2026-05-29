#!/usr/bin/env python3
"""Build question-type-aware grounded reasoning data.

For each MCQ example, the question-type classifier output decides the
trace shape:

  bbox_benefit = high   → select relevant bboxes + derive relations + grounded short trace
  bbox_benefit = medium → bbox if a relevant box is found, else no-bbox short trace
  bbox_benefit = low    → no-bbox short reasoning trace, do NOT force bboxes

Answers go through normalize_answer_tags.py (no first-character fallback).
Unrecoverable answers are dropped, not silently stamped.

Inputs:
  --input-sft         baseline ShareGPT JSON (already answer-normalized)
  --classification    classify_mcq_question_type.py JSONL output
  --bbox              qwen florence-format detection JSON(s)
  --output            output ShareGPT JSON path

Optional:
  --limit N           cap example count
  --max-selected-bboxes K (default 5)
  --max-relations P   (default 6)
  --dry-run           print 3 sample traces; write nothing
  --log-failed        write <output>.failed.jsonl

Usage (CPU-side, smoke):
    python build_qtype_region_relation_data.py \
        --input-sft cs231n_project/data/normalized/lgt_sft_30k_train.normalized.json \
        --classification cs231n_project/data/qtype_region_relation/qtype_classification.jsonl \
        --bbox /mnt/home/virginiac-nvid-15dda7/qwen_bbox_florence_format.json \
        --output cs231n_project/data/qtype_region_relation/qtype_region_relation_smoke.json \
        --limit 100 --log-failed --verbose
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

SELF_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF_DIR.parent / 'utils'))
sys.path.insert(0, str(SELF_DIR))

from bbox_loader import load_bbox_index, stem_of  # noqa: E402
from select_relevant_bboxes import select_relevant_bboxes  # noqa: E402
from derive_bbox_relations import format_relations_block  # noqa: E402
from normalize_answer_tags import (
    extract_choices_from_user,
    normalize_answer,
    _extract_user_text,
)  # noqa: E402

DEFAULT_BBOX = os.environ.get("BBOX_JSON", "data/qwen_bbox_florence_format.json")


# -- helpers ------------------------------------------------------------------
def _img_dim_index(paths):
    """stem -> (W, H) from the qwen florence JSON."""
    dims = {}
    for p in paths:
        for rec in json.load(open(p)):
            stem = (rec.get("example_id") or rec.get("image_id")
                    or Path(rec.get("filename") or "").stem)
            w, h = rec.get("img_width"), rec.get("img_height")
            if stem and w and h:
                dims[str(stem)] = (int(w), int(h))
    return dims


def _assistant_content(ex):
    for m in (ex.get("messages") or []):
        if m.get("role") == "assistant":
            c = m.get("content")
            return c if isinstance(c, str) else ""
    return ""


def _set_assistant_content(ex, new_content):
    for m in ex.get("messages") or []:
        if m.get("role") == "assistant":
            m["content"] = new_content
            return
    ex.setdefault("messages", []).append({"role": "assistant", "content": new_content})


def _split_q_and_choices(user_text):
    choices = extract_choices_from_user(user_text)
    idx = user_text.find("(A)")
    question = user_text[:idx].strip() if idx > 0 else user_text.strip()
    return question, choices


def _build_grounded_trace(letter, question, selected, img_w, img_h, max_pairs, qtype):
    """High-benefit trace with bboxes + relations."""
    evidence = "\n".join(
        f"{i+1}. {lab}: <bbox>{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}</bbox>"
        for i, (lab, b) in enumerate(selected)
    ) or "(none available)"
    relations = format_relations_block(selected, img_w, img_h, max_pairs=max_pairs).strip()
    if not relations:
        relations = "- (no derivable relations)"
    return (
        "<think>\n"
        f"Question type: {qtype}\n\n"
        "Relevant visual evidence:\n"
        f"{evidence}\n\n"
        f"Derived spatial evidence:\n{relations}\n\n"
        "Reasoning:\n"
        f"Based on the derived spatial evidence, option ({letter}) is the best answer.\n"
        "</think>\n"
        f"<answer>({letter})</answer>"
    )


def _build_nobbox_trace(letter, qtype):
    """Low/medium-benefit trace without bboxes."""
    return (
        "<think>\n"
        f"Question type: {qtype}\n\n"
        "Reasoning:\n"
        "The answer can be inferred from the overall image context without "
        "explicit bbox evidence.\n"
        "</think>\n"
        f"<answer>({letter})</answer>"
    )


# -- main pipeline ------------------------------------------------------------
def run(args):
    data = json.load(open(args.input_sft))
    if args.limit > 0:
        data = data[: args.limit]

    cls_by_idx = {}
    with open(args.classification) as f:
        for line in f:
            r = json.loads(line)
            cls_by_idx[r["idx"]] = r

    bbox_paths = [Path(p) for p in (args.bbox or [DEFAULT_BBOX])]
    bbox_index = load_bbox_index(bbox_paths,
                                 skip_generic_labels=True,
                                 drop_empty_whole_image=True,
                                 verbose=args.verbose)
    dims = _img_dim_index(bbox_paths)

    out = []
    failed = []
    qtype_hist = Counter()
    benefit_hist = Counter()
    if len(cls_by_idx) < len(data):
        import sys
        print(f"WARN: classification JSONL has {len(cls_by_idx)} entries but input has {len(data)} "
              f"examples; {len(data)-len(cls_by_idx)} will be dropped (no_classification).", file=sys.stderr)
    bbox_use_by_benefit = Counter()
    drop_reasons = Counter()
    n_with_relation = 0

    for i, ex in enumerate(data):
        cls = cls_by_idx.get(i)
        if not cls:
            drop_reasons["no_classification"] += 1
            failed.append({"idx": i, "reason": "no_classification"})
            continue
        qt = cls["question_type"]
        benefit = cls["bbox_benefit"]
        qtype_hist[qt] += 1
        benefit_hist[benefit] += 1

        # answer letter via robust normalizer
        user_text = _extract_user_text(ex.get("messages") or [])
        choices = extract_choices_from_user(user_text)
        assistant = _assistant_content(ex)
        letter, reason = normalize_answer(assistant, choices,
                                          (ex.get("metadata") or {}).get("gold_label"))
        if letter is None or letter not in "ABCD":
            drop_reasons[f"unrecoverable_answer:{reason}"] += 1
            failed.append({"idx": i, "reason": f"answer:{reason}"})
            continue

        question, _ = _split_q_and_choices(user_text)
        images = ex.get("images") or []
        stem = stem_of(images[0]) if images else None
        detections = bbox_index.get(stem) or []
        img_w, img_h = dims.get(stem, (1024, 1024))

        # Build trace per benefit class
        new_content = None
        used_bbox = False
        if benefit == "high" and detections:
            selected = select_relevant_bboxes(
                question=question, choices=choices,
                gold_answer=letter,
                original_trace=assistant,
                detections=detections,
                img_w=img_w, img_h=img_h,
                max_k=args.max_selected_bboxes,
            )
            if selected:
                new_content = _build_grounded_trace(letter, question, selected,
                                                    img_w, img_h,
                                                    args.max_relations, qt)
                used_bbox = True
                n_with_relation += 1
        elif benefit == "medium" and detections:
            selected = select_relevant_bboxes(
                question=question, choices=choices,
                gold_answer=letter,
                original_trace=assistant,
                detections=detections,
                img_w=img_w, img_h=img_h,
                max_k=args.max_selected_bboxes,
                fallback_topk_by_score_area=0,  # do NOT fall back for medium
            )
            if selected:
                new_content = _build_grounded_trace(letter, question, selected,
                                                    img_w, img_h,
                                                    args.max_relations, qt)
                used_bbox = True
                n_with_relation += 1

        if new_content is None:
            # low-benefit OR no bboxes / no relevant boxes for high/medium
            new_content = _build_nobbox_trace(letter, qt)

        bbox_use_by_benefit[(benefit, used_bbox)] += 1

        ex2 = dict(ex)
        ex2["messages"] = [dict(m) for m in (ex.get("messages") or [])]
        _set_assistant_content(ex2, new_content)
        meta = dict(ex.get("metadata") or {})
        meta.update({
            "question_type": qt,
            "bbox_benefit": benefit,
            "qtype_confidence": cls["confidence"],
            "qtype_rationale": cls["rationale"],
            "qtype_used_bbox": used_bbox,
            "answer_letter": letter,
            "answer_norm_reason": reason,
            "qtype_pipeline_version": "v1",
        })
        ex2["metadata"] = meta
        out.append(ex2)

    if args.dry_run:
        print(f"[dry-run] would write {len(out)} examples to {args.output}; "
              f"dropped {len(failed)}.")
        for ex in out[:3]:
            print("=" * 80)
            print(_assistant_content(ex)[:600])
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    if args.log_failed:
        fp = out_path.with_suffix(out_path.suffix + ".failed.jsonl")
        with fp.open("w") as f:
            for r in failed:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[failed] {len(failed)} → {fp}")

    report = {
        "input_sft": args.input_sft,
        "classification": args.classification,
        "n_input": len(data),
        "n_output": len(out),
        "n_dropped": len(failed),
        "qtype_distribution": dict(qtype_hist),
        "benefit_distribution": dict(benefit_hist),
        "bbox_used_count": {
            "high_with_bbox":   bbox_use_by_benefit.get(("high", True), 0),
            "high_no_bbox":     bbox_use_by_benefit.get(("high", False), 0),
            "medium_with_bbox": bbox_use_by_benefit.get(("medium", True), 0),
            "medium_no_bbox":   bbox_use_by_benefit.get(("medium", False), 0),
            "low_with_bbox":    bbox_use_by_benefit.get(("low", True), 0),
            "low_no_bbox":      bbox_use_by_benefit.get(("low", False), 0),
        },
        "drop_reasons": dict(drop_reasons),
        "relation_built_count": n_with_relation,
    }
    rp = out_path.with_suffix(out_path.suffix + ".report.json")
    with rp.open("w") as f:
        json.dump(report, f, indent=2)

    print(f"[output] {len(out)} examples → {out_path}")
    print(f"[report] → {rp}")
    print("\nqtype distribution:")
    for qt, c in sorted(qtype_hist.items(), key=lambda kv: -kv[1]):
        print(f"  {qt:<24} {c:6d}")
    print("\nbbox usage by benefit:")
    for k, v in report["bbox_used_count"].items():
        print(f"  {k:<22} {v:6d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-sft", required=True)
    p.add_argument("--classification", required=True)
    p.add_argument("--bbox", nargs="+", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-selected-bboxes", type=int, default=5)
    p.add_argument("--max-relations", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-failed", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
