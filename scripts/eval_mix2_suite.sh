#!/usr/bin/env bash
# mix2 evaluation suite for one run: 8 benchmarks x audio compression ratio, position mode read from the checkpoint.
#   bash scripts/eval_mix2_suite.sh rf_split_host_TVMCT            # model at runs/<name>/final
#   MODEL=/path/final bash scripts/eval_mix2_suite.sh <name>
# Benchmarks: chronusav_fps05 (V2T/A2T grounding), longvale_tvg, chronusav_cap (T2V/T2A/V2A/A2V captions), sonic_o1
# (Task 3, segment-relative), unav100, daily_omni, worldsense. jointavbench_shuf (options shuffled, about 1 h 50 min per
# setting) is supported but off by default: BENCHES="jointavbench_shuf" bash scripts/eval_mix2_suite.sh <name>.
# Frame-rate checks: chronusav_fps1 / chronusav_fps025 (the 2000 ChronusAV test videos at 1 / 0.25 fps) and
# longvale_tvg_fps1.
# Settings: "1.0" = no audio compression; "def" = threshold 0.625402 (main-suite default, about 1.65-1.76x); 1.3 / 2.0 /
# 2.5 / 3.0 = achieved ratio, threshold calibrated per benchmark on 100 of its videos (eval/ratio_calib/calib.json for
# ChronusAV / LongVALE / SONIC-O1, calib_mix2.json for the rest; the caption set shares ChronusAV's videos).
# Output: eval/mix2/<bench>/<name>_<setting>; a finished (bench, setting) is skipped. Video is never compressed.
# Inference-only variants: EXTRA_ARGS is appended to every evaluation command, output goes to
# ${OUT_ROOT}/<bench>/<name>_<TAG>_<setting>, e.g.
#   EXTRA_ARGS="--vision_t scaled --vision_t_sec 4" OUT_ROOT=eval/diag_clock TAG=vt_scaled SETTINGS=def \
#     bash scripts/eval_mix2_suite.sh rf_off_host
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" PYTHONUNBUFFERED=1
name="${1:?usage: eval_mix2_suite.sh <run name>}"
model="${MODEL:-runs/${name}/final}"
SETTINGS="${SETTINGS:-def}"
BENCHES="${BENCHES:-chronusav_fps05 longvale_tvg chronusav_cap sonic_o1 unav100 daily_omni worldsense}"
DEFAULT_THRESHOLD=0.625402
CAV_VIDEOS="${CAV_VIDEOS:-data/chronusav/raw_videos/test/test}"

threshold_for() {  # bench ratio -> calibrated threshold
  python3 - "$1" "$2" <<'EOF'
import json, sys
bench, ratio = sys.argv[1], sys.argv[2]
key = {"chronusav_fps05": "chronusav", "chronusav_fps1": "chronusav", "chronusav_fps025": "chronusav",
       "chronusav_cap": "chronusav", "longvale_tvg": "longvale", "longvale_tvg_fps1": "longvale",
       "jointavbench_shuf": "jointavbench"}.get(bench, bench)
table = {}
for f in ("eval/ratio_calib/calib.json", "eval/ratio_calib/calib_mix2.json"):
    try:
        table.update(json.load(open(f)))
    except FileNotFoundError:
        pass
print(table[key]["threshold_for"][str(float(ratio)).rstrip("0").rstrip(".")])
EOF
}

for setting in ${SETTINGS}; do
  for bench in ${BENCHES}; do
    out="${OUT_ROOT:-eval/mix2}/${bench}/${name}_${TAG:+${TAG}_}${setting}"
    if [[ -f "${out}/summary.json" ]]; then echo "[mix2-eval] skip ${out}"; continue; fi
    compressor=similarity
    case "${setting}" in
      1.0) compressor=none; threshold=1.0 ;;
      def) threshold="${DEFAULT_THRESHOLD}" ;;
      *)   threshold="$(threshold_for "${bench}" "${setting}")" || { echo "[mix2-eval] no threshold for ${bench} ${setting}"  >&2; exit 1; } ;;
    esac
    mkdir -p "${out}"
    echo "[mix2-eval] $(date '+%F %T') start ${bench} ${name} ${setting} (${compressor}, threshold ${threshold})"
    env_common=(MODEL="${model}" OUT_DIR="${out}" COMPRESSOR="${compressor}" THRESHOLD="${threshold}")
    case "${bench}" in
      chronusav_fps05|chronusav_fps1|chronusav_fps025)
        case "$bench" in
          chronusav_fps05) fps=0.5 ;;
          chronusav_fps1) fps=1 ;;
          chronusav_fps025) fps=0.25 ;;
        esac
        env "${env_common[@]}" ANNOTATIONS=data/chronusav/chronusav_fps05_grounding.json VIDEO_ROOT="${CAV_VIDEOS}" \
          bash scripts/eval_longvale_8gpu.sh --fps "$fps" ${EXTRA_ARGS:-} ;;
      longvale_tvg)
        env "${env_common[@]}" bash scripts/eval_longvale_8gpu.sh --fps 0.5 ${EXTRA_ARGS:-} ;;
      longvale_tvg_fps1)
        env "${env_common[@]}" bash scripts/eval_longvale_8gpu.sh --fps 1 ${EXTRA_ARGS:-} ;;
      chronusav_cap)
        env "${env_common[@]}" ANNOTATIONS=data/chronusav/chronusav_fps05_caption.json VIDEO_ROOT="${CAV_VIDEOS}" \
          bash scripts/eval_chronusav_caption_8gpu.sh ${EXTRA_ARGS:-} ;;
      sonic_o1|unav100)
        if [[ "${bench}" == sonic_o1 ]]; then ann=data/sonic_o1/sonic_o1_relative.json; root=data/raw/sonic_o1
        else ann=data/unav100/unav100_test.json; root=data/raw/unav100/videos; fi
        cp "${ann}" "${out}/annotations.json"
        env "${env_common[@]}" ANNOTATIONS="${ann}" VIDEO_ROOT="${root}" SKIP_SCORE=1 \
          bash scripts/eval_chronusav_caption_8gpu.sh ${EXTRA_ARGS:-}
        python scripts/score_av_grounding.py "${out}" --annotations "${out}/annotations.json" > "${out}/score.log" 2>&1 ;;
      daily_omni|worldsense|jointavbench_shuf)
        ann="data/avqa/${bench}.json"
        cp "${ann}" "${out}/annotations.json"
        env "${env_common[@]}" ANNOTATIONS="${ann}" VIDEO_ROOT="data/raw/${bench%_shuf}/videos" SKIP_SCORE=1 \
          bash scripts/eval_chronusav_caption_8gpu.sh ${EXTRA_ARGS:-}
        python scripts/score_avqa.py "${out}" --annotations "${out}/annotations.json" > "${out}/score.log" 2>&1 ;;
      *) echo "[mix2-eval] unknown bench ${bench}"  >&2; exit 1 ;;
    esac
    echo "[mix2-eval] $(date '+%F %T') ${bench} ${name} ${setting} exit $?"
  done
done
echo "[mix2-eval] $(date '+%F %T') done ${name}"
