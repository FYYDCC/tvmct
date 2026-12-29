#!/usr/bin/env bash
# ChronusAV T2V/T2A/V2A/A2V description on 8 GPUs, then per-task BLEU4/METEOR/ROUGE_L/CIDEr.
set -euo pipefail

MODEL="${MODEL:?set MODEL}"
ANNOTATIONS="${ANNOTATIONS:-data/chronusav/chronusav_fps05_caption.json}"
VIDEO_ROOT="${VIDEO_ROOT:-data/chronusav/raw_videos/test/test}"
OUT_DIR="${OUT_DIR:?set OUT_DIR}"
NUM_GPUS="${NUM_GPUS:-8}"
COMPRESSOR="${COMPRESSOR:-similarity}"
THRESHOLD="${THRESHOLD:-0.625402}"

mkdir -p "${OUT_DIR}"
pids=()
for ((rank = 0; rank < NUM_GPUS; rank++)); do
  CUDA_VISIBLE_DEVICES="${rank}" python -m dcrope.eval_chronusav_caption \
    --model "${MODEL}" \
    --annotations "${ANNOTATIONS}" \
    --video_root "${VIDEO_ROOT}" \
    --compressor "${COMPRESSOR}" \
    --threshold "${THRESHOLD}" \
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
  echo "At least one ChronusAV caption shard failed; inspect ${OUT_DIR}/shard_*.log" >&2
  exit 1
fi

[[ "${SKIP_SCORE:-0}" == 1 ]] && exit 0
python scripts/score_chronusav_caption.py "${OUT_DIR}"/shard_*.jsonl --annotations "${ANNOTATIONS}" --out "${OUT_DIR}/summary.json" \
  ${SCORE_TASKS:+--tasks "${SCORE_TASKS}"}
