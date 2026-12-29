"""Single-factor ablations of randfps_lv_cav_full.jsonl, row-aligned with it and with shift_lv_cav_full.jsonl.

  fpsonly:   the base manifest (fixed-fps shifts: 30 %, delta in [120, 600] s) with the random fps of randfps
  shiftonly: the randfps manifest (60 % shifts over [0, 1800 - duration] s) back at the fixed 0.5 fps

Both keep the sample set, the per-row fps draws and the per-row shifts of the two parents, so each differs from
randfps in exactly one factor.

  python scripts/build_randfps_ablation_manifests.py
"""
from __future__ import annotations

import argparse
import json

from build_window_manifest import AUDIO_TOKENS_PER_SEC, VIDEO_TOKENS_PER_SEC_AT_1FPS


def set_fps(row: dict, fps: float) -> dict:
    row["videos"][0]["fps"] = fps
    if "window" in row["meta"]:
        row["meta"]["window"]["fps"] = fps
    duration = float(row["duration"])
    text_tokens = int(row["meta"].get("estimated_text_tokens", 200))
    row["meta"]["estimated_total_tokens_1x"] = int(duration * (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * fps)) + text_tokens
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    m = "data/raw/long_omni/manifests"
    parser.add_argument("--base", default=f"{m}/shift_lv_cav_full.jsonl")
    parser.add_argument("--randfps", default=f"{m}/randfps_lv_cav_full.jsonl")
    parser.add_argument("--fpsonly_out", default=f"{m}/fpsonly_lv_cav_full.jsonl")
    parser.add_argument("--shiftonly_out", default=f"{m}/shiftonly_lv_cav_full.jsonl")
    parser.add_argument("--fixed_fps", type=float, default=0.5)
    args = parser.parse_args()

    n = shifted_fps = shifted_shift = 0
    with open(args.base, encoding="utf-8") as fb, open(args.randfps, encoding="utf-8") as fr, \
            open(args.fpsonly_out, "w", encoding="utf-8") as fo, open(args.shiftonly_out, "w", encoding="utf-8") as so:
        for line_b, line_r in zip(fb, fr, strict=True):
            base, rand = json.loads(line_b), json.loads(line_r)
            if base["id"] != rand["id"]:
                raise ValueError(f"row {n}: {base['id']} != {rand['id']}")
            fo.write(json.dumps(set_fps(base, rand["videos"][0]["fps"]), ensure_ascii=False) + "\n")
            so.write(json.dumps(set_fps(rand, args.fixed_fps), ensure_ascii=False) + "\n")
            shifted_fps += bool(base["videos"][0].get("time_shift"))
            shifted_shift += bool(rand["videos"][0].get("time_shift"))
            n += 1
    print(f"{n} rows; fpsonly shifted {shifted_fps} -> {args.fpsonly_out}; shiftonly shifted {shifted_shift} -> {args.shiftonly_out}")


if __name__ == "__main__":
    main()
