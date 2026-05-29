import os
#!/usr/bin/env python3
"""Build the LGT-bbox-REGEN ShareGPT split from a Stage-2 regen jsonl.

Purpose:
    Consume the Reasoning-Regeneration Agent's Stage-2 output (a JSONL of
    re-generated, bbox-conditioned reasoning traces) and emit a ShareGPT
    JSON list whose assistant messages have been replaced with those new
    traces. System/user messages and image attachments are preserved.

    Until the regen jsonl exists, --dry-run / --stub mode synthesizes
    [REGEN_STUB]-prefixed examples so downstream plumbing can be tested.

Example:
    python cs231n_project/scripts/build_lgt_bbox_regen.py \\
        --input-sft cs231n_project/data/lgt_sft_30k_train.json \\
        --output cs231n_project/data/bbox_ablation/lgt_bbox_regen_train.json \\
        --split train --limit 20 --dry-run --stub

I/O schema:
    Input  --input-sft   : ShareGPT JSON list (LGT baseline split).
    Input  --regen-jsonl : Stage-2 output JSONL, expected schema:
        {"mcq_unique_id": "...", "image_id": "...", "image_path": "...",
         "raw_trace": "<think>...</think> <answer>X</answer>",
         "detections_used": [{"label": "...", "bbox": [x1,y1,x2,y2]}, ...]}
    Output               : ShareGPT JSON list (compact); regen traces in the
                           assistant message; metadata.bbox_variant =
                           "lgt_regen" (or "lgt_regen_stub" in stub mode).
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'utils'))
sys.path.insert(0, str(SCRIPT_DIR))

from bbox_builder_common import (  # noqa: E402
    build_regen_argparser,
    run_regen_builder,
)

DEFAULT_INPUT_SFT = os.environ.get("LGT_SFT_TRAIN", "data/lgt_sft_30k_train.json")


def main() -> int:
    ap = build_regen_argparser(DEFAULT_INPUT_SFT)
    args = ap.parse_args()
    return run_regen_builder(args, source_label="LGT")


if __name__ == "__main__":
    sys.exit(main())
