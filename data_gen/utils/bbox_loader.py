"""Shared bbox-index loader for the bbox-ablation builders.

Purpose:
    Load one or more bbox-source JSONs (Florence-2 / Qwen self-grounding format)
    and return a uniform index keyed by *image stem* (basename minus extension)
    that downstream builders can look up by image path.

Example:
    >>> from bbox_loader import load_bbox_index
    >>> idx = load_bbox_index([Path("qwen_bbox_florence_format.json")])
    >>> idx["train_03891"]
    [("dog", [18, 615, 889, 1672]), ("penguin", [845, 696, 1344, 1547])]

Schema accepted (autodetected per-record):
    Florence-2 / Qwen format (preferred):
        {"filename": "train_00000.jpg",
         "box_format": "xyxy" | "xywh",
         "bboxes": [[x1,y1,x2,y2], ...],
         "bboxes_labels": ["dog", ...],
         "bboxes_scores": [0.9, ...]}
        Optional `example_id` overrides `filename` stem as the index key.

Caveat:
    `lgt_bbox_complete.json` has 82.6% of records with a single empty-label
    box covering the whole image. We drop those via the
    `_is_empty_whole_image` filter unless the caller passes
    `drop_empty_whole_image=False`.

This module intentionally re-implements (rather than imports) the indexing
logic from `lgt_run/repo/inject_bbox_traces.build_bbox_index` because we need
slightly different return values (a list of (label, xyxy) tuples preserving
order and scores, instead of a dict of label -> [boxes]) and because
`lgt_run/repo` is not always importable from this checkout. The
score/dedup/normalization conventions match the upstream module —
attribution: derived from inject_bbox_traces.py (V. Cao's lgt_run repo).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable


Box = list[float]  # always xyxy in absolute pixels by the time we return


def _to_xyxy(box: list[float], box_format: str) -> Box | None:
    """Normalize a single bbox to xyxy. Returns None on malformed input."""
    if not box or len(box) != 4:
        return None
    try:
        a, b, c, d = [float(x) for x in box]
    except (TypeError, ValueError):
        return None
    if box_format == "xywh":
        x1, y1, w, h = a, b, c, d
        return [x1, y1, x1 + w, y1 + h]
    # default to xyxy
    return [a, b, c, d]


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _is_empty_whole_image(
    label: str, box: Box, img_w: float | None, img_h: float | None,
    coverage_threshold: float = 0.95,
) -> bool:
    """True iff label is empty AND box covers ~the whole image.

    This filters the LGT-bbox-complete fallback's degenerate single-record
    entries that pin one big box on every image with no label.
    """
    if label and label.strip():
        return False
    if not img_w or not img_h:
        # No dimensions -> we can't tell. Be conservative: drop only if label is empty.
        return True
    x1, y1, x2, y2 = box
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    area = w * h
    img_area = img_w * img_h
    if img_area <= 0:
        return True
    return (area / img_area) >= coverage_threshold


def _validate_schema(record: dict, source: str) -> None:
    """Abort with a clear message if the record shape is not what we expect."""
    keys = set(record.keys())
    required = {"filename", "bboxes", "bboxes_labels"}
    missing = required - keys
    if missing:
        print(
            f"ERROR: bbox source {source} record missing required keys: "
            f"{sorted(missing)}. First record keys: {sorted(keys)}.\n"
            f"Sample: {json.dumps(record, default=str)[:400]}",
            file=sys.stderr,
        )
        raise SystemExit(2)


def load_bbox_index(
    paths: Iterable[Path] | Iterable[str],
    *,
    min_score: float = 0.0,
    max_per_image: int | None = None,
    dedup_iou_threshold: float = 0.9,
    drop_empty_whole_image: bool = True,
    skip_generic_labels: bool = True,
    verbose: bool = False,
) -> dict[str, list[tuple[str, Box]]]:
    """Build a {image_stem: [(label, [x1,y1,x2,y2]), ...]} index.

    Args:
        paths: list of bbox-source JSON files (Florence-2 / Qwen schema).
        min_score: drop boxes with score below this (if scores present).
        max_per_image: cap the number of boxes per image (top scores kept).
        dedup_iou_threshold: drop a (label, box) pair whose box has IoU >= T
            with a *different-label* box already accepted on the same image.
            Mirrors `inject_bbox_traces.build_bbox_index` behaviour.
        drop_empty_whole_image: filter the LGT degenerate-record case.
        skip_generic_labels: drop empty/generic labels even if not whole-image.
        verbose: print per-source summary stats to stderr.

    Returns:
        {image_stem: [(label, xyxy)]} with deterministic ordering.
    """
    generic = {"item", "object", "thing", "items", "objects", "things"}

    # First pass: raw collection grouped by stem, with score for sorting.
    raw: dict[str, list[tuple[str, Box, float]]] = defaultdict(list)
    per_source_counts: dict[str, int] = {}
    img_size: dict[str, tuple[float | None, float | None]] = {}

    for path in paths:
        p = Path(path)
        records = json.loads(p.read_text())
        if not isinstance(records, list):
            print(
                f"ERROR: bbox source {p} is not a list (got {type(records).__name__}).",
                file=sys.stderr,
            )
            raise SystemExit(2)
        if records:
            _validate_schema(records[0], source=str(p))
        kept_in_source = 0
        for rec in records:
        if not _schema_checked:
            _validate_schema(rec, path)
            _schema_checked = True
            fname = rec.get("filename") or ""
            stem = rec.get("example_id") or fname.rsplit(".", 1)[0]
            if not stem:
                continue
            box_format = rec.get("box_format") or "xyxy"
            labels = rec.get("bboxes_labels") or []
            boxes = rec.get("bboxes") or []
            scores = rec.get("bboxes_scores") or [1.0] * len(boxes)
            if len(labels) != len(boxes):
                continue
            iw = rec.get("img_width")
            ih = rec.get("img_height")
            img_size[stem] = (iw, ih)
            for lab, box, sc in zip(labels, boxes, scores):
                lab_norm = (lab or "").strip().lower()
                xyxy = _to_xyxy(box, box_format)
                if xyxy is None:
                    continue
                if sc is None:
                    sc = 1.0
                if sc < min_score:
                    continue
                if drop_empty_whole_image and _is_empty_whole_image(
                    lab_norm, xyxy, iw, ih
                ):
                    continue
                if skip_generic_labels and (not lab_norm or lab_norm in generic):
                    continue
                raw[stem].append((lab_norm, xyxy, float(sc)))
                kept_in_source += 1
        per_source_counts[str(p)] = kept_in_source
        if verbose:
            print(
                f"[bbox_loader] {p.name}: {len(records)} records, "
                f"{kept_in_source} usable (label, bbox) pairs",
                file=sys.stderr,
            )

    # Second pass: dedup near-duplicate cross-label boxes, cap per image,
    # and return integer-rounded xyxy.
    index: dict[str, list[tuple[str, Box]]] = {}
    for stem, triples in raw.items():
        triples.sort(key=lambda t: t[2], reverse=True)  # high-score first
        kept: list[tuple[str, Box]] = []
        for lab, box, _sc in triples:
            if dedup_iou_threshold is not None and dedup_iou_threshold < 1.0:
                if any(
                    other_lab != lab and _iou(box, other_box) >= dedup_iou_threshold
                    for other_lab, other_box in kept
                ):
                    continue
            kept.append((lab, [round(float(c)) for c in box]))
            if max_per_image is not None and len(kept) >= max_per_image:
                break
        if kept:
            index[stem] = kept

    if verbose:
        print(
            f"[bbox_loader] index built: {len(index)} images with >=1 usable bbox "
            f"(sources: {per_source_counts})",
            file=sys.stderr,
        )
    return index


def stem_of(image_path: str | Path) -> str:
    """Return the image stem used as the bbox-index key."""
    return Path(image_path).stem


def label_to_boxes(detections: list[tuple[str, Box]]) -> dict[str, list[Box]]:
    """Collapse a [(label, box)] list into {label: [box, ...]} for injection."""
    out: dict[str, list[Box]] = defaultdict(list)
    for lab, box in detections:
        out[lab].append(box)
    return dict(out)


if __name__ == "__main__":
    # Tiny self-check when run directly: load primary source, print stats.
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bbox",
        action="append",
        required=True,
        help="Path to bbox-source JSON (repeatable).",
    )
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--max-per-image", type=int, default=None)
    args = ap.parse_args()

    idx = load_bbox_index(
        [Path(p) for p in args.bbox],
        min_score=args.min_score,
        max_per_image=args.max_per_image,
        verbose=True,
    )
    n = len(idx)
    if n:
        first_stem = next(iter(idx))
        print(f"images_indexed={n}  example: {first_stem} -> {idx[first_stem][:3]}")
    else:
        print("no images indexed")
