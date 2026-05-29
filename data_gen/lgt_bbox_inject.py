import os
#!/usr/bin/env python3
"""Build the LGT-bbox-INJECTION ShareGPT split (post-hoc <bbox> tag insertion).

Purpose:
    Take an existing LGT SFT split (lgt_sft_30k_<split>.json) and emit a
    parallel ShareGPT JSON with <bbox>x1,y1,x2,y2</bbox> tags inserted into
    the assistant `<think>...</think>` block by the proven injector from
    `lgt_run/repo/inject_bbox_traces.inject_bboxes`. The reasoning trace is
    NOT regenerated — this is the post-hoc injection branch of the ablation.

Example:
    python cs231n_project/scripts/build_lgt_bbox_injection.py \\
        --input-sft cs231n_project/data/lgt_sft_30k_train.json \\
        --bbox /mnt/home/virginiac-nvid-15dda7/qwen_bbox_florence_format.json \\
        --output cs231n_project/data/bbox_ablation/lgt_bbox_inject_train.json \\
        --split train --limit 20 --dry-run

I/O schema:
    Input  --input-sft: ShareGPT JSON list ({messages, images, metadata}).
    Input  --bbox     : one or more Florence-2/Qwen bbox-source JSONs.
    Output            : ShareGPT JSON list (compact) with <bbox> tags inserted,
                        metadata.bbox_variant = "lgt_injection".
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'utils'))
sys.path.insert(0, str(SCRIPT_DIR))

from bbox_builder_common import (  # noqa: E402
    build_injection_argparser,
    run_injection_builder,
)

DEFAULT_INPUT_SFT = os.environ.get("LGT_SFT_TRAIN", "data/lgt_sft_30k_train.json")


def main() -> int:
    ap = build_injection_argparser(DEFAULT_INPUT_SFT)
    args = ap.parse_args()
    return run_injection_builder(args, source_label="LGT")


if __name__ == "__main__":
    sys.exit(main())
