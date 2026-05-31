#!/usr/bin/env python3
"""Build a unified per-image evidence index from bbox/OCR JSONL files.

The dropped evidence files are image-level JSONL records, while the existing
dataset builders want fast lookup by DOCCI image stem. This script normalizes
Qwen boxes, Florence boxes, and EasyOCR regions into one JSONL record per image:

    {
      "image_id": "train_00000",
      "image_file": "train_00000.jpg",
      "image_width": 1536,
      "image_height": 2048,
      "qwen_objects": [...],
      "florence_objects": [...],
      "ocr_regions": [...]
    }

The output is still JSONL so it stays streamable, but each line is directly
usable as an evidence bundle for trace regeneration.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_QWEN = "data/qwen_bboxes_with_color_stats_lgt_full.jsonl"
DEFAULT_FLORENCE = "data/florence2_bboxes_with_color_stats_lgt_full.jsonl"
DEFAULT_OCR = "data/easyocr_lgt_full.jsonl"
DEFAULT_OUTPUT = "data/evidence/lgt_evidence_index.jsonl"


def image_id_from_file(image_file: str | None) -> str | None:
    if not image_file:
        return None
    return Path(image_file).stem


def load_jsonl_by_image(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            image_id = image_id_from_file(record.get("image_file")) or record.get("example_id")
            if not image_id:
                raise ValueError(f"{path}:{line_no}: missing image_file/example_id")
            if image_id in records:
                raise ValueError(f"{path}:{line_no}: duplicate image id {image_id}")
            records[image_id] = record
    return records


def compact_color_stats(color_stats: dict[str, Any] | None, include_top_colors: bool) -> dict[str, Any] | None:
    if not color_stats:
        return None
    out = {
        "dominant_rgb": color_stats.get("dominant_rgb"),
        "dominant_hex": color_stats.get("dominant_hex"),
        "dominant_fraction": color_stats.get("dominant_fraction"),
        "area_fraction": color_stats.get("area_fraction"),
    }
    inner = color_stats.get("inner_crop") or {}
    if inner:
        out["inner_dominant_rgb"] = inner.get("dominant_rgb")
        out["inner_dominant_hex"] = inner.get("dominant_hex")
        out["inner_dominant_fraction"] = inner.get("dominant_fraction")
    if include_top_colors:
        out["top_colors"] = color_stats.get("top_colors")
        if inner:
            out["inner_top_colors"] = inner.get("top_colors")
    return {k: v for k, v in out.items() if v is not None}


def normalize_object(
    obj: dict[str, Any],
    *,
    source: str,
    include_color: bool,
    include_top_colors: bool,
) -> dict[str, Any]:
    bbox_original = obj.get("bbox_original") or obj.get("bbox_2d") or obj.get("bbox_raw")
    out = {
        "source": source,
        "label": obj.get("label"),
        "bbox_original": bbox_original,
        "bbox_normalized": obj.get("bbox_normalized"),
        "object_index": obj.get("object_index"),
    }
    if source == "qwen":
        out["bbox_model"] = obj.get("bbox_qwen")
        out["label_in_description"] = obj.get("label_in_description")
    elif source == "florence":
        out["bbox_model"] = obj.get("bbox_raw")
    if include_color:
        color_stats = compact_color_stats(obj.get("color_stats"), include_top_colors)
        if color_stats:
            out["color_stats"] = color_stats
    return {k: v for k, v in out.items() if v is not None}


def normalize_ocr_region(region: dict[str, Any]) -> dict[str, Any]:
    out = {
        "source": "easyocr",
        "text": region.get("text"),
        "confidence": region.get("confidence"),
        "bbox_original": region.get("bbox_original"),
        "bbox_normalized": region.get("bbox_normalized"),
        "quad_original": region.get("quad_original"),
        "quad_normalized": region.get("quad_normalized"),
        "source_pass": region.get("source_pass"),
    }
    return {k: v for k, v in out.items() if v is not None}


def sorted_objects(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(obj: dict[str, Any]) -> tuple[float, int]:
        color = obj.get("color_stats") or {}
        area = color.get("area_fraction")
        if isinstance(area, (int, float)):
            return (-float(area), int(obj.get("object_index") or 0))
        bbox = obj.get("bbox_original") or [0, 0, 0, 0]
        if isinstance(bbox, list) and len(bbox) == 4:
            bbox_area = max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))
            return (-bbox_area, int(obj.get("object_index") or 0))
        return (0.0, int(obj.get("object_index") or 0))

    return sorted(objects, key=key)


def sorted_ocr(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(regions, key=lambda r: float(r.get("confidence") or 0.0), reverse=True)


def build_index(args: argparse.Namespace) -> dict[str, Any]:
    qwen = load_jsonl_by_image(Path(args.qwen)) if args.qwen else {}
    florence = load_jsonl_by_image(Path(args.florence)) if args.florence else {}
    ocr = load_jsonl_by_image(Path(args.ocr)) if args.ocr else {}

    all_ids = sorted(set(qwen) | set(florence) | set(ocr))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stats: Counter[str] = Counter()
    with out_path.open("w") as handle:
        for image_id in all_ids:
            base = qwen.get(image_id) or florence.get(image_id) or ocr.get(image_id) or {}
            image_file = base.get("image_file") or f"{image_id}.jpg"
            qwen_objects = [
                normalize_object(
                    obj,
                    source="qwen",
                    include_color=args.include_color,
                    include_top_colors=args.include_top_colors,
                )
                for obj in (qwen.get(image_id, {}).get("objects") or [])
            ]
            florence_objects = [
                normalize_object(
                    obj,
                    source="florence",
                    include_color=args.include_color,
                    include_top_colors=args.include_top_colors,
                )
                for obj in (florence.get(image_id, {}).get("objects") or [])
            ]
            ocr_regions = [
                normalize_ocr_region(region)
                for region in (ocr.get(image_id, {}).get("text_regions") or [])
            ]

            record = {
                "image_id": image_id,
                "image_file": image_file,
                "image_width": base.get("image_width"),
                "image_height": base.get("image_height"),
                "sources_present": {
                    "qwen": image_id in qwen,
                    "florence": image_id in florence,
                    "easyocr": image_id in ocr,
                },
                "qwen_objects": sorted_objects(qwen_objects),
                "florence_objects": sorted_objects(florence_objects),
                "ocr_regions": sorted_ocr(ocr_regions),
                "invalid_counts": {
                    "qwen": len(qwen.get(image_id, {}).get("invalid_description_labels") or []),
                    "florence": len(florence.get(image_id, {}).get("invalid_items") or []),
                    "easyocr": len(ocr.get(image_id, {}).get("invalid_items") or []),
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["records"] += 1
            stats["qwen_records"] += int(image_id in qwen)
            stats["florence_records"] += int(image_id in florence)
            stats["ocr_records"] += int(image_id in ocr)
            stats["qwen_objects"] += len(qwen_objects)
            stats["florence_objects"] += len(florence_objects)
            stats["ocr_regions"] += len(ocr_regions)

    report = {
        "output": str(out_path),
        "include_color": args.include_color,
        "include_top_colors": args.include_top_colors,
        "stats": dict(stats),
        "missing": {
            "qwen": len(set(all_ids) - set(qwen)),
            "florence": len(set(all_ids) - set(florence)),
            "easyocr": len(set(all_ids) - set(ocr)),
        },
    }
    report_path = out_path.with_suffix(out_path.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", default=DEFAULT_QWEN)
    parser.add_argument("--florence", default=DEFAULT_FLORENCE)
    parser.add_argument("--ocr", default=DEFAULT_OCR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--include-color", action="store_true", default=True)
    parser.add_argument("--no-include-color", dest="include_color", action="store_false")
    parser.add_argument("--include-top-colors", action="store_true")
    args = parser.parse_args()

    report = build_index(args)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
