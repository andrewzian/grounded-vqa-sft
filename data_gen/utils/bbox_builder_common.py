"""Internal shared CLI runners for the bbox-ablation dataset builders.

This module is consumed by:
  - build_lpt_bbox_injection.py
  - build_lgt_bbox_injection.py
  - build_lpt_bbox_regen.py
  - build_lgt_bbox_regen.py

It exists because the LPT and LGT variants are 95% the same: only the
default --input-sft path and the dataset-source label differ. Per the
project spec, the shared logic lives outside the four builder scripts so
they each remain short and easy to audit.

Two runners:
  run_injection_builder(args, source_label)  — post-hoc <bbox> tag injection
  run_regen_builder(args, source_label)      — apply Stage-2 regen jsonl,
                                                 with --stub / --dry-run plumbing
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from bbox_loader import load_bbox_index, label_to_boxes, stem_of  # noqa: E402
from bbox_prompt_utils import (  # noqa: E402
    apply_regen_trace_to_example,
    inject_bbox_into_sharegpt_example,
    stub_regen_trace,
)

DEFAULT_BBOX_PATH = os.environ.get("BBOX_JSON", "data/qwen_bbox_florence_format.json")
DEFAULT_OUT_DIR = Path(os.environ.get("DATA_DIR", "data"))


# ---------- shared argparse construction ----------------------------------

def _add_common_args(ap: argparse.ArgumentParser, default_input_sft: str) -> None:
    ap.add_argument(
        "--input-sft",
        default=default_input_sft,
        help=f"Path to one ShareGPT split (default: {default_input_sft})",
    )
    ap.add_argument("--output", required=True, help="Path to write enriched ShareGPT JSON.")
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N examples (0 = all).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats and a sample; do not write the output file.",
    )
    ap.add_argument(
        "--split",
        choices=["train", "dev", "test"],
        default="train",
        help="Informational split label (used in log lines + sample tagging).",
    )
    ap.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Deterministic seed for any sampling.",
    )
    ap.add_argument(
        "--log-failed",
        action="store_true",
        help="Write a <output>.failed.jsonl sidecar of un-enriched examples.",
    )
    ap.add_argument("--verbose", action="store_true")


def build_injection_argparser(default_input_sft: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    _add_common_args(ap, default_input_sft)
    ap.add_argument(
        "--bbox",
        action="append",
        default=None,
        help=f"Bbox-source JSON (repeatable; default: {DEFAULT_BBOX_PATH}).",
    )
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--max-per-image", type=int, default=None)
    ap.add_argument(
        "--no-drop-empty-whole-image",
        action="store_true",
        help="Disable the LGT degenerate-record filter.",
    )
    return ap


def build_regen_argparser(default_input_sft: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    _add_common_args(ap, default_input_sft)
    ap.add_argument(
        "--regen-jsonl",
        default=None,
        help="Path to the Reasoning-Regeneration Agent's Stage-2 jsonl. "
             "Required unless --dry-run or --stub is set.",
    )
    ap.add_argument(
        "--stub",
        action="store_true",
        help="Force stub mode (synthesize [REGEN_STUB] examples even outside --dry-run).",
    )
    ap.add_argument(
        "--stub-count",
        type=int,
        default=20,
        help="Number of stub examples to generate when in stub/dry-run mode.",
    )
    return ap


# ---------- atomic write helper -------------------------------------------

def _atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


# ---------- INJECTION runner ----------------------------------------------

def run_injection_builder(args: argparse.Namespace, source_label: str) -> int:
    random.seed(args.random_seed)

    bbox_paths = [Path(p) for p in (args.bbox or [DEFAULT_BBOX_PATH])]
    sft_path = Path(args.input_sft)
    if not sft_path.is_file():
        print(f"ERROR: --input-sft not found: {sft_path}", file=sys.stderr)
        return 2

    print(
        f"[{source_label}/{args.split}] loading bbox index from {bbox_paths}",
        file=sys.stderr,
    )
    index = load_bbox_index(
        bbox_paths,
        min_score=args.min_score,
        max_per_image=args.max_per_image,
        drop_empty_whole_image=not args.no_drop_empty_whole_image,
        verbose=args.verbose,
    )
    print(f"[{source_label}/{args.split}] bbox index: {len(index)} images", file=sys.stderr)

    data = json.loads(sft_path.read_text())
    if args.limit and args.limit > 0:
        data = data[: args.limit]

    n_total = len(data)
    counts = Counter()
    total_injections = 0
    failed_records: list[dict] = []
    sample_preview: list[dict] = []

    for ex in data:
        imgs = ex.get("images") or []
        if not imgs:
            counts["no-image"] += 1
            failed_records.append({"reason": "no-image", "metadata": ex.get("metadata", {})})
            continue
        stem = stem_of(imgs[0])
        dets = index.get(stem)
        if not dets:
            counts["no-bbox"] += 1
            failed_records.append({"reason": "no-bbox", "image_stem": stem})
            continue
        l2b = label_to_boxes(dets)
        ex, stats = inject_bbox_into_sharegpt_example(ex, l2b)
        if not stats["had_assistant"]:
            counts["no-assistant"] += 1
            failed_records.append({"reason": "no-assistant", "image_stem": stem})
            continue
        if stats["injections"] == 0:
            counts["no-injection"] += 1
            failed_records.append(
                {
                    "reason": "no-injection",
                    "image_stem": stem,
                    "available_labels": sorted(l2b.keys()),
                }
            )
            continue
        counts["enriched"] += 1
        total_injections += stats["injections"]
        # Stamp metadata so downstream training/eval can filter by variant.
        meta = ex.setdefault("metadata", {})
        meta["bbox_variant"] = f"{source_label.lower()}_injection"
        meta["bbox_injections"] = stats["injections"]
        meta["bbox_labels_used"] = stats["labels_used"]
        if len(sample_preview) < 3:
            asst = next(
                (m["content"] for m in ex["messages"] if m["role"] == "assistant"),
                "",
            )
            sample_preview.append(
                {
                    "split": args.split,
                    "image_stem": stem,
                    "injections": stats["injections"],
                    "assistant_head": asst[:300],
                }
            )

    # --- summary -----------------------------------------------------------
    print(f"\n--- {source_label} bbox-injection summary ({args.split}) ---")
    print(f"  --input-sft        : {sft_path}")
    print(f"  --bbox sources     : {[str(p) for p in bbox_paths]}")
    print(f"  --output           : {args.output}")
    print(f"  --limit            : {args.limit or 'all'}")
    print(f"  total examples     : {n_total}")
    print(f"  enriched           : {counts['enriched']}")
    print(f"  no-bbox            : {counts['no-bbox']}")
    print(f"  no-image           : {counts['no-image']}")
    print(f"  no-assistant       : {counts['no-assistant']}")
    print(f"  no-injection       : {counts['no-injection']}")
    print(f"  total tag insertions: {total_injections}")
    print(f"  sample preview:")
    for s in sample_preview:
        print(f"    [{s['image_stem']}] +{s['injections']} bbox(es)")
        print(f"      {s['assistant_head']!r}")

    if args.dry_run:
        print(f"[dry-run] not writing output", file=sys.stderr)
        return 0

    out_path = Path(args.output)
    _atomic_write_json(out_path, data)
    print(f"wrote {n_total} examples -> {out_path}", file=sys.stderr)

    if args.log_failed and failed_records:
        failed_path = out_path.with_suffix(out_path.suffix + ".failed.jsonl")
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        with failed_path.open("w") as f:
            for r in failed_records:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(failed_records)} failures -> {failed_path}", file=sys.stderr)

    return 0


# ---------- REGEN runner --------------------------------------------------

def _index_baseline_by_key(data: list[dict]) -> dict[str, int]:
    """Build {mcq_unique_id or image_id|question -> idx_in_data}."""
    idx: dict[str, int] = {}
    for i, ex in enumerate(data):
        meta = ex.get("metadata") or {}
        uid = meta.get("mcq_unique_id")
        if uid:
            idx[f"mcq:{uid}"] = i
        img_id = meta.get("image_id") or meta.get("example_id")
        # also key by image_id+first-user-content (for LPT which lacks mcq_unique_id)
        user_msg = next(
            (m["content"] for m in ex.get("messages", []) if m.get("role") == "user"),
            "",
        )
        if img_id:
            idx[f"img:{img_id}|{user_msg[:200]}"] = i
            # weak fallback: just the image id (first hit wins)
            idx.setdefault(f"img:{img_id}", i)
    return idx


def _match_baseline_index(idx: dict[str, int], regen_line: dict) -> int | None:
    uid = regen_line.get("mcq_unique_id")
    if uid and f"mcq:{uid}" in idx:
        return idx[f"mcq:{uid}"]
    img_id = regen_line.get("image_id")
    q = regen_line.get("mcq_question") or ""
    if img_id:
        key = f"img:{img_id}|{q[:200]}"
        if key in idx:
            return idx[key]
        if f"img:{img_id}" in idx:
            return idx[f"img:{img_id}"]
    return None


def run_regen_builder(args: argparse.Namespace, source_label: str) -> int:
    random.seed(args.random_seed)

    sft_path = Path(args.input_sft)
    if not sft_path.is_file():
        print(f"ERROR: --input-sft not found: {sft_path}", file=sys.stderr)
        return 2

    data = json.loads(sft_path.read_text())
    if args.limit and args.limit > 0:
        data = data[: args.limit]
    n_total = len(data)

    regen_path = Path(args.regen_jsonl) if args.regen_jsonl else None
    stub_mode = args.stub or args.dry_run or (regen_path is None) or (
        regen_path is not None and not regen_path.is_file()
    )

    if stub_mode:
        if regen_path is None:
            print(
                f"[{source_label}/{args.split}] no --regen-jsonl provided; "
                f"running in STUB mode",
                file=sys.stderr,
            )
        elif not regen_path.is_file():
            print(
                f"[{source_label}/{args.split}] regen jsonl not yet on disk "
                f"({regen_path}); running in STUB mode",
                file=sys.stderr,
            )
        else:
            print(f"[{source_label}/{args.split}] STUB mode forced", file=sys.stderr)

        # synthesize stubs by copying the first N baseline examples
        n_stub = max(5, min(args.stub_count, n_total))
        stub_examples: list[dict] = []
        for ex in data[:n_stub]:
            ex_copy = json.loads(json.dumps(ex))  # deep copy via json round-trip
            asst = next(
                (m["content"] for m in ex_copy["messages"] if m["role"] == "assistant"),
                "",
            )
            apply_regen_trace_to_example(
                ex_copy,
                raw_trace=stub_regen_trace(asst),
                detections_used=[],
                note=None,  # already prefixed by stub_regen_trace
            )
            ex_copy.setdefault("metadata", {})["bbox_variant"] = (
                f"{source_label.lower()}_regen_stub"
            )
            stub_examples.append(ex_copy)

        print(f"\n--- {source_label} bbox-regen summary ({args.split}) [STUB] ---")
        print(f"  --input-sft     : {sft_path}")
        print(f"  --output        : {args.output}")
        print(f"  --regen-jsonl   : {regen_path or '(none)'}")
        print(f"  --limit         : {args.limit or 'all'}")
        print(f"  total baseline  : {n_total}")
        print(f"  stub examples   : {len(stub_examples)}")
        print(f"  sample preview:")
        for s in stub_examples[:3]:
            asst = next(
                (m["content"] for m in s["messages"] if m["role"] == "assistant"),
                "",
            )
            stem = Path((s.get("images") or [""])[0]).stem
            print(f"    [{stem}] {asst[:160]!r}")

        if args.dry_run:
            print(f"[dry-run] not writing output", file=sys.stderr)
            return 0

        out_path = Path(args.output)
        _atomic_write_json(out_path, stub_examples)
        print(f"wrote {len(stub_examples)} stub examples -> {out_path}", file=sys.stderr)
        return 0

    # --- real regen merge path -------------------------------------------
    print(
        f"[{source_label}/{args.split}] reading regen jsonl: {regen_path}",
        file=sys.stderr,
    )
    baseline_idx = _index_baseline_by_key(data)
    counts = Counter()
    out: list[dict] = []
    failed_records: list[dict] = []

    with regen_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                counts["bad-json"] += 1
                failed_records.append({"reason": "bad-json", "error": str(e), "line_head": line[:120]})
                continue
            i = _match_baseline_index(baseline_idx, rec)
            if i is None:
                counts["no-baseline-match"] += 1
                failed_records.append(
                    {
                        "reason": "no-baseline-match",
                        "mcq_unique_id": rec.get("mcq_unique_id"),
                        "image_id": rec.get("image_id"),
                    }
                )
                continue
            ex_copy = json.loads(json.dumps(data[i]))
            raw_trace = rec.get("raw_trace") or rec.get("extended_cot") or ""
            if not raw_trace:
                counts["empty-trace"] += 1
                failed_records.append(
                    {"reason": "empty-trace", "mcq_unique_id": rec.get("mcq_unique_id")}
                )
                continue
            apply_regen_trace_to_example(
                ex_copy,
                raw_trace=raw_trace,
                detections_used=rec.get("detections_used") or [],
            )
            ex_copy.setdefault("metadata", {})["bbox_variant"] = (
                f"{source_label.lower()}_regen"
            )
            out.append(ex_copy)
            counts["enriched"] += 1

    print(f"\n--- {source_label} bbox-regen summary ({args.split}) ---")
    print(f"  --input-sft       : {sft_path}")
    print(f"  --regen-jsonl     : {regen_path}")
    print(f"  --output          : {args.output}")
    print(f"  total baseline    : {n_total}")
    print(f"  enriched          : {counts['enriched']}")
    print(f"  no-baseline-match : {counts['no-baseline-match']}")
    print(f"  empty-trace       : {counts['empty-trace']}")
    print(f"  bad-json          : {counts['bad-json']}")

    if args.dry_run:
        print(f"[dry-run] not writing output", file=sys.stderr)
        return 0

    out_path = Path(args.output)
    _atomic_write_json(out_path, out)
    print(f"wrote {len(out)} examples -> {out_path}", file=sys.stderr)

    if args.log_failed and failed_records:
        failed_path = out_path.with_suffix(out_path.suffix + ".failed.jsonl")
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        with failed_path.open("w") as f:
            for r in failed_records:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(failed_records)} failures -> {failed_path}", file=sys.stderr)
    return 0
