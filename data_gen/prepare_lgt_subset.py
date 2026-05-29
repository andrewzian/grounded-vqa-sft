#!/usr/bin/env python3
"""
Prepare a 30K image-diverse subsample from nvidia/LongGroundedThoughts for SFT.
Strategy: sample N_IMAGES unique images, then take QUESTIONS_PER_IMAGE per image —
mirroring LPT's structure (~500 images x 60 questions = 30K).
"""
import os
import json
import random
import pandas as pd
from pathlib import Path
from datasets import load_dataset

DOCCI_IMG_DIR       = Path(os.environ.get("DOCCI_IMG_DIR", "/workspace/docci/images"))
OUTPUT_DIR          = Path(os.environ.get("OUTPUT_DIR", "/workspace/cs231n_project/data"))
N_IMAGES            = int(os.environ.get("N_IMAGES", 500))
QUESTIONS_PER_IMAGE = int(os.environ.get("QUESTIONS_PER_IMAGE", 60))
SEED                = int(os.environ.get("SEED", 42))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(SEED)

# Question type canonical mapping — merge noisy 90+ labels into 5 types
TYPE_MAP = {
    "spatial": "Spatial Reasoning",
    "recognition": "Recognition",
    "count": "Counting",
    "causal": "Causal Reasoning",
    "object": "Object Analysis",
}

def canonicalize_type(t: str) -> str:
    t_lower = t.lower()
    for key, canonical in TYPE_MAP.items():
        if key in t_lower:
            return canonical
    return "Other"

def extract_question_type(system_msg: str) -> str:
    import re
    m = re.search(r'capability of "([^"]+)"', system_msg)
    return m.group(1) if m else "unknown"

def main():
    print("Loading nvidia/LongGroundedThoughts from cache...")
    ds = load_dataset("nvidia/LongGroundedThoughts")["train"]
    print(f"Total samples: {len(ds)}")

    # Build per-image buckets with type diversity
    print("Building image buckets...")
    buckets: dict[str, list] = {}
    for row in ds:
        import json as _json
        meta = row["metadata"]
        if isinstance(meta, str):
            meta = _json.loads(meta)
        img_id = meta.get("image_id", "")
        if img_id not in buckets:
            buckets[img_id] = []
        buckets[img_id].append(row)

    print(f"Unique images: {len(buckets)}")

    # Sample N_IMAGES images
    all_image_ids = list(buckets.keys())
    random.shuffle(all_image_ids)
    selected_ids = all_image_ids[:N_IMAGES]

    records = []
    skipped = 0
    for img_id in selected_ids:
        candidates = buckets[img_id]

        # Sort by canonical type to pick diverse questions
        by_type: dict[str, list] = {}
        for row in candidates:
            sys_msg = row["messages"][0]["content"] if row["messages"] else ""
            qtype = canonicalize_type(extract_question_type(sys_msg))
            by_type.setdefault(qtype, []).append(row)

        # Round-robin across types to fill QUESTIONS_PER_IMAGE slots
        selected_rows = []
        type_lists = list(by_type.values())
        i = 0
        while len(selected_rows) < QUESTIONS_PER_IMAGE and any(type_lists):
            bucket = type_lists[i % len(type_lists)]
            if bucket:
                selected_rows.append(bucket.pop(0))
            i += 1

        for row in selected_rows:
            # Resolve image path
            image_file = f"{img_id}.jpg"
            image_path = DOCCI_IMG_DIR / image_file
            if not image_path.exists():
                skipped += 1
                continue

            import json as _json
            meta = row["metadata"]
            if isinstance(meta, str):
                meta = _json.loads(meta)

            records.append({
                "messages": row["messages"],
                "images": [str(image_path.absolute())],
                "metadata": {
                    "image_id": img_id,
                    "mcq_unique_id": meta.get("mcq_unique_id", ""),
                    "source": "LGT"
                }
            })

    print(f"Valid records: {len(records)} | Skipped (missing image): {skipped}")
    print(f"Unique images in output: {len(set(r['metadata']['image_id'] for r in records))}")

    out_path = OUTPUT_DIR / "lgt_sft_30k.json"
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
