#!/usr/bin/env python3
"""
Prepare LongPerceptualThoughts-30k (LPT) for SFT training via LLaMA-Factory.
Downloads sft.csv, merges with DOCCI images, outputs LLaMA-Factory JSON.
"""
import os
import ast
import json
import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download

DOCCI_IMG_DIR = Path(os.environ.get("DOCCI_IMG_DIR", "/workspace/docci/images"))
OUTPUT_DIR    = Path(os.environ.get("OUTPUT_DIR", "/workspace/cs231n_project/data"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("Downloading LPT SFT CSV...")
    sft_path = hf_hub_download(
        repo_id="andrewliao11/LongPerceptualThoughts-30k",
        filename="sft.csv",
        repo_type="dataset"
    )
    sft = pd.read_csv(sft_path)
    print(f"Loaded {len(sft)} rows, {sft['example_id'].nunique()} unique images")

    records = []
    skipped = 0
    for _, row in sft.iterrows():
        image_file = f"{row['example_id']}.jpg"
        image_path = DOCCI_IMG_DIR / image_file
        if not image_path.exists():
            skipped += 1
            continue

        try:
            messages = ast.literal_eval(row["messages"])
        except Exception:
            skipped += 1
            continue

        records.append({
            "messages": messages,
            "images": [str(image_path.absolute())],
            "metadata": {
                "example_id": row["example_id"],
                "cot_type": row.get("cot_type", ""),
                "source": "LPT"
            }
        })

    print(f"Valid records: {len(records)} | Skipped (missing image): {skipped}")

    out_path = OUTPUT_DIR / "lpt_sft_30k.json"
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
