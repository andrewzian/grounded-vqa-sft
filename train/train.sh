#!/usr/bin/env bash
# train.sh — LoRA SFT launcher for all grounded-reasoning arms
#
# Usage (on a GPU node with 8× H100):
#   bash train/train.sh <arm> [extra llamafactory-cli args]
#
# Arms:
#   lgt_baseline          — LGT, no bbox (4k)
#   lpt_baseline          — LPT, no bbox (4k)
#   lgt_bbox_inject       — LGT, post-hoc bbox injection
#   lgt_bbox_regen        — LGT, Stage-2 bbox-conditioned regen
#   lgt_qtype_rr_4k       — LGT, question-type-aware QRR (4k)
#   lgt_qtype_rr_full30k  — LGT, question-type-aware QRR (full ~20k)
#
# Required env vars:
#   MODEL_DIR   — directory containing Qwen2.5-VL-7B-Instruct/
#   DATA_DIR    — directory containing dataset_info.json + SFT JSON files
#   OUTPUT_DIR  — base directory for checkpoint output
#   LLAMAFACTORY_DIR — path to LLaMA-Factory repo root
#
# Optional:
#   CUDA_VISIBLE_DEVICES  (default: 0,1,2,3,4,5,6,7)
#   MASTER_PORT           (default: 29500)

set -euo pipefail

ARM="${1:-}"
if [[ -z "$ARM" ]]; then
  echo "Usage: $0 <arm> [extra llamafactory-cli args]" >&2
  echo "Arms: lgt_baseline | lpt_baseline | lgt_bbox_inject | lgt_bbox_regen | lgt_qtype_rr_4k | lgt_qtype_rr_full30k" >&2
  exit 2
fi
shift

# ── Required env checks ──────────────────────────────────────────────────────
: "${MODEL_DIR:?MODEL_DIR must be set to the directory containing Qwen2.5-VL-7B-Instruct}"
: "${DATA_DIR:?DATA_DIR must be set to the directory containing dataset_info.json}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set to the base checkpoint output directory}"
: "${LLAMAFACTORY_DIR:?LLAMAFACTORY_DIR must be set to the LLaMA-Factory repo root}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${REPO_ROOT}/train/configs"

case "$ARM" in
  lgt_baseline)         CONFIG="${CONFIG_DIR}/lgt_baseline.yaml" ;;
  lpt_baseline)         CONFIG="${CONFIG_DIR}/lpt_baseline.yaml" ;;
  lgt_bbox_inject)      CONFIG="${CONFIG_DIR}/lgt_bbox_inject.yaml" ;;
  lgt_bbox_regen)       CONFIG="${CONFIG_DIR}/lgt_bbox_regen.yaml" ;;
  lgt_qtype_rr_4k)      CONFIG="${CONFIG_DIR}/lgt_qtype_rr_4k.yaml" ;;
  lgt_qtype_rr_full30k) CONFIG="${CONFIG_DIR}/lgt_qtype_rr_full30k.yaml" ;;
  *) echo "ERROR: unknown arm '$ARM'" >&2; exit 2 ;;
esac

# Substitute env vars into config (MODEL_DIR, DATA_DIR, OUTPUT_DIR are placeholders in YAML)
RESOLVED_CONFIG="$(mktemp --suffix=.yaml)"
sed -e "s|\${MODEL_DIR}|${MODEL_DIR}|g" \
    -e "s|\${DATA_DIR}|${DATA_DIR}|g" \
    -e "s|\${OUTPUT_DIR}|${OUTPUT_DIR}|g" \
    "$CONFIG" > "$RESOLVED_CONFIG"

export DISABLE_VERSION_CHECK=1
export VLLM_USE_DEEP_GEMM=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

LOG_DIR="${OUTPUT_DIR}/${ARM}/logs"
mkdir -p "$LOG_DIR"

echo "================================================================"
echo " LoRA SFT: $ARM"
echo "   config   : $CONFIG"
echo "   data_dir : $DATA_DIR"
echo "   output   : ${OUTPUT_DIR}/${ARM}"
echo "   GPUs     : $CUDA_VISIBLE_DEVICES"
echo "================================================================"

cd "$LLAMAFACTORY_DIR"
FORCE_TORCHRUN=1 llamafactory-cli train "$RESOLVED_CONFIG" "$@" \
  2>&1 | tee "$LOG_DIR/train.log"

rm -f "$RESOLVED_CONFIG"
echo "[done] $ARM"
