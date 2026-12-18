#!/usr/bin/env bash
set -euo pipefail

# Two-phase joint MAFENet training on DFC19 + WV3/DBGT GeoJSON.
#   ./train_mafenet_geojson.sh                  # transfer learning + fine tuning
#   RUN_TL=false ./train_mafenet_geojson.sh     # reuse existing TL weights
#   RUN_FT=false ./train_mafenet_geojson.sh     # transfer learning only

DFC19_ROOT="${DFC19_ROOT:-/data/waste/volume-estimation/dfc19}"
GEOJSON="${GEOJSON:-/data/waste/volume-estimation/dataset/processed_dbgt_added/dataset_dual_split.geojson}"
RGB_STATS="${RGB_STATS:-/data/waste/volume-estimation/dataset/processed_dbgt_added/wv3_rgb_stats.json}"
OUTPUT_BASE="${OUTPUT_BASE:-/data/waste/volume-estimation/output/mafenet/geojson_joint_dbgt_added}"

ENCODER="${ENCODER:-vitl}"
PRETRAINED="${PRETRAINED:-/home/dev/MAFENet/checkpoints/depth_anything_v2_${ENCODER}.pth}"
# Raw-data validity threshold. Each valid target tile is then shifted to min=0.
MIN_DEPTH="${MIN_DEPTH:--50.0}"
MAX_DEPTH="${MAX_DEPTH:-80.0}"
PROCESS_RES="${PROCESS_RES:-518}"
CROP_SIZE="${CROP_SIZE:-0}"
EXTRA_DATASET_WEIGHT="${EXTRA_DATASET_WEIGHT:-0.5}"
SAMPLING_MODE="${SAMPLING_MODE:-shuffle}"
HEAD_LR_MULTIPLIER="${HEAD_LR_MULTIPLIER:-10.0}"
GRAD_WEIGHT="${GRAD_WEIGHT:-0.25}"
GRAD_SCALES="${GRAD_SCALES:-4}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
AMP="${AMP:---amp}"

TL_EPOCHS="${TL_EPOCHS:-100}"
# With HEAD_LR_MULTIPLIER=10 this gives an effective head LR of 1e-4.
TL_LR="${TL_LR:-1e-5}"
TL_BATCH_SIZE="${TL_BATCH_SIZE:-10}"
TL_PATIENCE="${TL_PATIENCE:-15}"
TL_WARMUP_EPOCHS="${TL_WARMUP_EPOCHS:-2}"

FT_EPOCHS="${FT_EPOCHS:-100}"
FT_LR="${FT_LR:-1e-5}"
FT_BATCH_SIZE="${FT_BATCH_SIZE:-6}"
FT_PATIENCE="${FT_PATIENCE:-15}"
FT_WARMUP_EPOCHS="${FT_WARMUP_EPOCHS:-2}"
FT_RESUME="${FT_RESUME:-}"

RUN_TL="${RUN_TL:-true}"
RUN_FT="${RUN_FT:-true}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_mafenet_geojson.py"
TL_OUTPUT="${OUTPUT_BASE}/tl"
TL_WEIGHTS="${TL_OUTPUT}/best_weights.pth"
FT_OUTPUT="${OUTPUT_BASE}/ft"

for required in "${DFC19_ROOT}" "${GEOJSON}" "${RGB_STATS}" "${PRETRAINED}" "${TRAIN_SCRIPT}"; do
    if [[ ! -e "${required}" ]]; then
        echo "[ERROR] Required path not found: ${required}"
        exit 1
    fi
done

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"

common_args() {
    local output_dir="$1" batch_size="$2" epochs="$3" lr="$4" patience="$5" warmup="$6"
    printf '%s\n' \
        --data-root "${DFC19_ROOT}" \
        --geojson "${GEOJSON}" \
        --rgb-stats "${RGB_STATS}" \
        --output-dir "${output_dir}" \
        --encoder "${ENCODER}" \
        --pretrained-from "${PRETRAINED}" \
        --min-depth "${MIN_DEPTH}" \
        --max-depth "${MAX_DEPTH}" \
        --process-res "${PROCESS_RES}" \
        --crop-size "${CROP_SIZE}" \
        --extra-dataset-weight "${EXTRA_DATASET_WEIGHT}" \
        --sampling-mode "${SAMPLING_MODE}" \
        --head-lr-multiplier "${HEAD_LR_MULTIPLIER}" \
        --grad-weight "${GRAD_WEIGHT}" \
        --grad-scales "${GRAD_SCALES}" \
        --grad-clip "${GRAD_CLIP}" \
        --weight-decay "${WEIGHT_DECAY}" \
        --num-workers "${NUM_WORKERS}" \
        --batch-size "${batch_size}" \
        --epochs "${epochs}" \
        --lr "${lr}" \
        --early-stop-patience "${patience}" \
        --warmup-epochs "${warmup}" \
        ${AMP}
}

if [[ "${RUN_TL}" == "true" ]]; then
    mkdir -p "${TL_OUTPUT}"
    if [[ -f "${TL_WEIGHTS}" ]]; then
        echo "[SKIP] TL weights already exist: ${TL_WEIGHTS}"
    else
        echo "[INFO] Phase 1: frozen-backbone transfer learning"
        mapfile -t TL_ARGS < <(common_args "${TL_OUTPUT}" "${TL_BATCH_SIZE}" "${TL_EPOCHS}" "${TL_LR}" "${TL_PATIENCE}" "${TL_WARMUP_EPOCHS}")
        python "${TRAIN_SCRIPT}" "${TL_ARGS[@]}" --freeze-backbone --save-weights-only \
            2>&1 | tee "${TL_OUTPUT}/tl_$(date +%Y%m%d_%H%M%S).log"
    fi
fi

if [[ "${RUN_FT}" == "true" ]]; then
    if [[ -z "${FT_RESUME}" ]]; then
        FT_RESUME="${TL_WEIGHTS}"
    fi
    if [[ ! -f "${FT_RESUME}" ]]; then
        echo "[ERROR] Fine-tuning checkpoint not found: ${FT_RESUME}"
        exit 1
    fi
    mkdir -p "${FT_OUTPUT}"
    echo "[INFO] Phase 2: full-network fine tuning from ${FT_RESUME}"
    mapfile -t FT_ARGS < <(common_args "${FT_OUTPUT}" "${FT_BATCH_SIZE}" "${FT_EPOCHS}" "${FT_LR}" "${FT_PATIENCE}" "${FT_WARMUP_EPOCHS}")
    python "${TRAIN_SCRIPT}" "${FT_ARGS[@]}" --resume "${FT_RESUME}" \
        2>&1 | tee "${FT_OUTPUT}/ft_$(date +%Y%m%d_%H%M%S).log"
fi

echo "[INFO] Training completed."
