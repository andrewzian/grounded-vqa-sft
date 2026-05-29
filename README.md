# Grounded VQA SFT

Supervised fine-tuning of **Qwen2.5-VL-7B** on grounded visual reasoning traces.
Ablation study across four data-generation strategies on the DOCCI benchmark.

**Paper:** [Question-Type-Aware Region-to-Relation Grounded Reasoning](https://github.com/virginiakm1988/cs231n-long-grounding-thoughts)

---

## Key Results

Eval on V\*Bench / CV-Bench / MMVP / RealWorldQA / MMStar (5-benchmark average, Qwen2.5-VL-7B LoRA, 1 epoch).

| Method | Trace | Bbox use | Avg | Δ vs baseline |
|---|---|---|---:|---:|
| LGT baseline (4k, no bbox) | LGT long-thought | — | 62.05 | — |
| LGT + bbox injection | LGT | post-hoc string-match | 44.16 | −17.9 |
| LGT + bbox regen | LGT | Stage-2 conditioned | 59.74 | −2.3 |
| **LGT + qtype_rr (4k)** ⭐ | LGT | qtype-routed QRR | **62.99** | **+0.94** |
| **LGT + qtype_rr (full 30k)** ⭐ | LGT | qtype-routed QRR | **64.40** | **+1.60** |
| LPT baseline (4k, no bbox) | LPT short-thought | — | 64.88 | — |
| Zero-shot (no SFT) | — | — | 64.21 | — |

**Main finding:** bbox grounding hurts when applied uniformly. Routing it to question types that benefit (spatial, localization, counting, containment) gives the first method to beat the same-scale no-bbox baseline.

---

## Repository Layout

```
grounded-vqa-sft/
├── data_gen/
│   ├── prepare_lgt_subset.py       # Step 0a: download & sample LGT subset
│   ├── prepare_lpt_data.py         # Step 0b: download LPT data
│   ├── normalize_answers.py        # Step 1:  answer normalization
│   ├── lgt_bbox_inject.py          # Step 2a: post-hoc bbox injection
│   ├── lgt_bbox_regen.py           # Step 2b: Stage-2 bbox-conditioned regen
│   ├── lgt_qtype_rr/
│   │   ├── classify_qtype.py       # Step 2c-i:  question-type classification
│   │   ├── filter_by_benefit.py    # Step 2c-ii: bbox-benefit filtering
│   │   ├── build_dataset.py        # Step 2c-iii: QRR SFT data construction
│   │   └── validate_dataset.py    # Step 2c-iv: data gate (run before training)
│   └── utils/                      # Shared helpers (bbox loading, spatial utils)
│       ├── bbox_loader.py
│       ├── select_bboxes.py
│       ├── derive_relations.py
│       ├── region_relation_utils.py
│       ├── bbox_prompt_utils.py
│       └── bbox_builder_common.py
├── train/
│   ├── train.sh                    # Training launcher (all arms)
│   └── configs/
│       ├── lgt_baseline.yaml
│       ├── lpt_baseline.yaml
│       ├── lgt_bbox_inject.yaml
│       ├── lgt_bbox_regen.yaml
│       ├── lgt_qtype_rr_4k.yaml
│       └── lgt_qtype_rr_full30k.yaml
└── eval/
    ├── eval_hf.py                  # HF-batched inference + scoring
    ├── eval_vllm.py                # vLLM inference (faster, needs GPU)
    ├── score_by_qtype.py           # Per-question-type accuracy breakdown
    └── aggregate_results.py        # Build comparison table from eval dirs
```

---

## Setup

```bash
git clone https://github.com/virginiakm1988/grounded-vqa-sft
cd grounded-vqa-sft
pip install -r requirements.txt

# LLaMA-Factory (training backend)
git clone https://github.com/hiyouga/LLaMA-Factory
cd LLaMA-Factory && pip install -e ".[torch,metrics]" && cd ..
```

**Required env vars** (set once per session or in `.env`):

```bash
export MODEL_DIR=/path/to/models            # contains Qwen2.5-VL-7B-Instruct/
export DATA_DIR=/path/to/grounded-vqa-sft/data   # where SFT JSONs + dataset_info.json go
export OUTPUT_DIR=/path/to/checkpoints      # where LoRA adapters are written
export LLAMAFACTORY_DIR=/path/to/LLaMA-Factory
export BBOX_JSON=/path/to/qwen_bbox_florence_format.json   # Qwen self-grounding detections
export DOCCI_IMG_DIR=/path/to/docci/images  # DOCCI image directory
```

---

## Step 0 — Prepare datasets

### LGT (Long Grounded Thoughts) subset

Downloads `nvidia/LongGroundedThoughts` from HuggingFace, samples 500 images × 60 questions,
and resolves image paths against your local DOCCI copy.

```bash
DOCCI_IMG_DIR=$DOCCI_IMG_DIR \
OUTPUT_DIR=$DATA_DIR \
N_IMAGES=500 QUESTIONS_PER_IMAGE=60 SEED=42 \
python data_gen/prepare_lgt_subset.py
# → $DATA_DIR/lgt_sft_30k.json  (≈30,000 examples)
```

### LPT (Long Perceptual Thoughts) data

Downloads `andrewliao11/LongPerceptualThoughts-30k` from HuggingFace.

```bash
DOCCI_IMG_DIR=$DOCCI_IMG_DIR \
OUTPUT_DIR=$DATA_DIR \
python data_gen/prepare_lpt_data.py
# → $DATA_DIR/lpt_sft_30k.json
```

Split train / dev / test (80/10/10 or use a deterministic split script of your choice).
Rename to `lgt_sft_30k_{train,dev,test}.json` and `lpt_sft_30k_{train,dev,test}.json`.

---

## Step 1 — Normalize answers

The raw LGT data contains text answers (`<answer>Rubber</answer>`). This step
maps them to single letters (A/B/C/D) and drops unrecoverable examples.

```bash
for SPLIT in train dev test; do
  python data_gen/normalize_answers.py --rewrite \
    --input  $DATA_DIR/lgt_sft_30k_${SPLIT}.json \
    --output $DATA_DIR/normalized/lgt_sft_30k_${SPLIT}.normalized.json \
    --dropped $DATA_DIR/normalized/lgt_sft_30k_${SPLIT}.dropped.jsonl
done
```

Verify:
```bash
python data_gen/normalize_answers.py --self-test   # 14/14 cases pass
```

---

## Step 2 — Build SFT data for each arm

### 2a — LGT bbox injection (post-hoc)

Splices `<bbox>x1,y1,x2,y2</bbox>` tags into existing Haiku traces by string-matching
object mentions against Qwen self-grounding detections.

```bash
for SPLIT in train dev test; do
  python data_gen/lgt_bbox_inject.py \
    --input-sft $DATA_DIR/normalized/lgt_sft_30k_${SPLIT}.normalized.json \
    --bbox      $BBOX_JSON \
    --output    $DATA_DIR/lgt_bbox_inject_${SPLIT}.json \
    --split     $SPLIT --log-failed
done
```

### 2b — LGT bbox regen (Stage-2 conditioned)

Applies pre-generated Stage-2 JSONL traces (re-generated with bbox context in the user prompt).
If you haven't run Stage-2 yet, use `--stub` for a smoke test.

```bash
for SPLIT in train dev test; do
  python data_gen/lgt_bbox_regen.py \
    --input-sft   $DATA_DIR/normalized/lgt_sft_30k_${SPLIT}.normalized.json \
    --regen-jsonl $DATA_DIR/stage2_regen_${SPLIT}.jsonl \
    --output      $DATA_DIR/lgt_bbox_regen_${SPLIT}.json \
    --split $SPLIT --log-failed
done
```

### 2c — LGT qtype_rr (question-type-aware region-to-relation) ⭐

**i. Classify question types** (CPU-only, <1 s over 30k examples):

```bash
for SPLIT in train dev test; do
  python data_gen/lgt_qtype_rr/classify_qtype.py \
    --input  $DATA_DIR/normalized/lgt_sft_30k_${SPLIT}.normalized.json \
    --output $DATA_DIR/qtype_rr/qtype_classification_${SPLIT}.jsonl
done
# Smoke-test first:
python data_gen/lgt_qtype_rr/classify_qtype.py --self-test   # 14/14 pass
```

**ii. Build QRR SFT data**:

```bash
for SPLIT in train dev test; do
  python data_gen/lgt_qtype_rr/build_dataset.py \
    --input-sft    $DATA_DIR/normalized/lgt_sft_30k_${SPLIT}.normalized.json \
    --classification $DATA_DIR/qtype_rr/qtype_classification_${SPLIT}.jsonl \
    --bbox         $BBOX_JSON \
    --output       $DATA_DIR/qtype_rr/lgt_qtype_rr_${SPLIT}.json \
    --max-selected-bboxes 5 --max-relations 6 --log-failed
done
```

Trace format (high-benefit examples):
```
<think>
Question type: spatial_relation

Relevant visual evidence:
1. cup: <bbox>120,300,260,500</bbox>
2. plate: <bbox>200,400,500,600</bbox>

Derived spatial evidence:
- cup is left_of plate.

Reasoning:
Based on the derived spatial evidence, option (B) is the best answer.
</think>
<answer>(B)</answer>
```

Low-benefit examples (OCR, global scene, commonsense) get a concise no-bbox trace.

**iii. Validate** (all gates must pass before training):

```bash
for SPLIT in train dev test; do
  python data_gen/lgt_qtype_rr/validate_dataset.py \
    --input $DATA_DIR/qtype_rr/lgt_qtype_rr_${SPLIT}.json --gate
done
```

**iv. Register datasets** in `$DATA_DIR/dataset_info.json`:

```json
{
  "lgt_qtype_region_relation_train": {
    "file_name": "/path/to/data/qtype_rr/lgt_qtype_rr_train.json",
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "images": "images"}
  }
}
```

---

## Step 3 — Train

Requires a GPU node (tested: 8× H100 SXM5 80 GB via slurm).

```bash
# Set env vars (see Setup above)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 4k ablation arm (≈10 min on 8× H100)
bash train/train.sh lgt_qtype_rr_4k

# Full 30k arm (≈30 min on 8× H100)
bash train/train.sh lgt_qtype_rr_full30k

# Baseline (no bbox)
bash train/train.sh lgt_baseline

# Other arms
bash train/train.sh lgt_bbox_inject
bash train/train.sh lgt_bbox_regen
```

LoRA recipe (all arms): rank 16 · α 32 · dropout 0.05 · all linear targets ·
vision tower frozen · LR 1e-4 cosine · BF16 · flash-attn fa2 · 1 epoch.

---

## Step 4 — Evaluate

### HF-batched (safer, works on any transformers install)

```bash
# The eval script auto-merges LoRA adapter → base model
export EVAL_OUT_ROOT=outputs/eval_results

python eval/eval_hf.py \
  --model_path $OUTPUT_DIR/lgt_qtype_rr_4k_1ep/checkpoint-125 \
  --label lgt_qtype_rr_4k_step125 \
  --split test --batch_size 4 \
  --out_root $EVAL_OUT_ROOT
```

### vLLM (faster, requires vllm ≥ 0.4, TP=4 for Qwen2.5-VL-7B)

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export EVAL_VLLM_TP=4

python eval/eval_vllm.py \
  --model_path $OUTPUT_DIR/lgt_qtype_rr_4k_1ep/checkpoint-125 \
  --label lgt_qtype_rr_4k_step125 \
  --split test --batch_size 16 \
  --out_root $EVAL_OUT_ROOT
```

Note: Qwen2.5-VL-7B has 28 attention heads — not divisible by 8. Use TP=4 (GPUs 0–3).

### Aggregate results table

```bash
python eval/aggregate_results.py \
  --results-dir $EVAL_OUT_ROOT \
  --top-k 1 \
  --output $EVAL_OUT_ROOT/comparison_table.md
```

### Per-question-type accuracy breakdown

```bash
python eval/score_by_qtype.py \
  --eval-dir $EVAL_OUT_ROOT/lgt_qtype_rr_4k_step125_test \
  --output   outputs/qtype_breakdown_qrr_4k.md
```

---

## Bbox detection source

All arms use **Qwen2.5-VL self-grounding** (`qwen_bbox_florence_format.json`):
- 14,838 DOCCI images, 99.9% coverage, mean 3.58 boxes/image
- Descriptive labels ("red traffic cone"), not fixed vocabulary
- Converted from Qwen native format to Florence-2-compatible JSON via `data_gen/utils/bbox_loader.py`

The file is not included in this repo (53 MB). To regenerate it, prompt Qwen2.5-VL-7B with
`<OPEN_VOCABULARY_DETECTION>` on each DOCCI image and convert via `bbox_loader.py`.

---

## How the subset is constructed

`data_gen/prepare_lgt_subset.py` samples from `nvidia/LongGroundedThoughts`:

1. Groups all MCQs by `image_id` → per-image buckets.
2. Samples `N_IMAGES=500` unique images uniformly at random (seed 42).
3. For each image, round-robins across canonical question types (Spatial, Recognition, Counting, Causal, Object) to select `QUESTIONS_PER_IMAGE=60` diverse examples.
4. Resolves image paths against `$DOCCI_IMG_DIR`; skips missing images.

Result: ≈30,000 MCQs over 500 images with type diversity per image.
After answer normalization (~17% dropped as unrecoverable), the training split
contains ~19,700 examples with clean single-letter answers.

---

## Citation

```bibtex
@misc{grounded-vqa-sft-2026,
  title  = {Question-Type-Aware Region-to-Relation Grounded Reasoning for VLM SFT},
  author = {Virginia C},
  year   = {2026},
  url    = {https://github.com/virginiakm1988/grounded-vqa-sft}
}
```
