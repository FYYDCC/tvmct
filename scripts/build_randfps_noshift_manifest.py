"""Random-frame-rate twin of noshift_lv_cav_xm.jsonl: same rows in the same order, no time shift, per-row fps.

Every row draws its fps from FPS_CHOICES (temporal grid of 8-2 s) among those whose estimated length fits the
sequence budget, so a vision ordinal no longer equals elapsed time. Used by the rf_* runs (vision t clock ablation).

  python scripts/build_randfps_noshift_manifest.py
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from build_randfps_ablation_manifests import set_fps
from build_randfps_manifest import FPS_CHOICES
from build_window_manifest import AUDIO_TOKENS_PER_SEC, VIDEO_TOKENS_PER_SEC_AT_1FPS


def main() -> None:
    parser = argparse.ArgumentParser()
    m = "data/raw/long_omni/manifests"
    parser.add_argument("--base", default=f"{m}/noshift_lv_cav_xm.jsonl")
    parser.add_argument("--out", default=f"{m}/randfps_noshift_xm.jsonl")
    parser.add_argument("--budget_tokens", type=int, default=38600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    fps_count, n, shifted = Counter(), 0, 0
    with open(args.base, encoding="utf-8") as fi, open(args.out, "w", encoding="utf-8") as fo:
        for line in fi:
            row = json.loads(line)
            shifted += bool(row["videos"][0].get("time_shift"))
            duration = float(row["duration"])
            text_tokens = int(row["meta"].get("estimated_text_tokens", 200))
            room = (args.budget_tokens - text_tokens - AUDIO_TOKENS_PER_SEC * duration) / (
                VIDEO_TOKENS_PER_SEC_AT_1FPS * duration
            )
            allowed = [f for f in FPS_CHOICES if f <= room + 1e-9] or [FPS_CHOICES[0]]
            fps = rng.choice(allowed)
            fps_count[round(fps, 3)] += 1
            fo.write(json.dumps(set_fps(row, fps), ensure_ascii=False) + "\n")
            n += 1
    if shifted:
        raise ValueError(f"{shifted} rows of {args.base} carry a time shift")
    print("fps", dict(sorted(fps_count.items())))
    print(f"{n} rows -> {args.out}")


if __name__ == "__main__":
    main()
