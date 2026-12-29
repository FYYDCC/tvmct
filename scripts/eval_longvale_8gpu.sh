#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-runs/longvale_split/final}"
ANNOTATIONS="${ANNOTATIONS:-data/raw/long_omni/test/LongVALE/longvale-annotations-eval.json}"
VIDEO_ROOT="${VIDEO_ROOT:-data/raw/long_omni/test/LongVALE/videos}"
OUT_DIR="${OUT_DIR:-eval/longvale/split_similarity}"
NUM_GPUS="${NUM_GPUS:-8}"
COMPRESSOR="${COMPRESSOR:-similarity}"
THRESHOLD="${THRESHOLD:-0.625402}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"

mkdir -p "${OUT_DIR}"
pids=()
for ((rank = 0; rank < NUM_GPUS; rank++)); do
  CUDA_VISIBLE_DEVICES="${rank}" python -m dcrope.eval_longvale \
    --model "${MODEL}" \
    --annotations "${ANNOTATIONS}" \
    --video_root "${VIDEO_ROOT}" \
    --compressor "${COMPRESSOR}" \
    --threshold "${THRESHOLD}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --num_shards "${NUM_GPUS}" \
    --shard_index "${rank}" \
    --out "${OUT_DIR}/shard_${rank}.jsonl" \
    "$@" \
    >"${OUT_DIR}/shard_${rank}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if ((failed)); then
  echo "At least one LongVALE evaluation shard failed; inspect ${OUT_DIR}/shard_*.log" >&2
  exit 1
fi

python scripts/score_longvale.py "${OUT_DIR}"/shard_*.jsonl --out "${OUT_DIR}/summary.json"
