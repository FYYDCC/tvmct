"""Random-frame-rate, wide-shift variant of shift_lv_cav_full.jsonl with exactly the same samples.

With a fixed 0.5 fps the vision ordinal (one step per 4 s temporal grid) equals elapsed time, so a split-mode model
can read time by counting grids instead of reading tau. Here every row draws its own fps (temporal grid of 2-8 s)
under the sequence budget, and a larger fraction of rows is placed later on the virtual timeline with a delta
anywhere in [0, max_session - duration], so neither the ordinal nor "clips start at 0" carries the clock.

Rows are re-taken unshifted from the source pair manifests by id, so the sample set (including the duplicated
top-up rows) is the one of the base manifest; only fps and time_shift are redrawn.

  python scripts/build_randfps_manifest.py
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

from build_shift_manifest import OTHER_TIME, REFERENCED, category, texts
from build_window_manifest import AUDIO_TOKENS_PER_SEC, VIDEO_TOKENS_PER_SEC_AT_1FPS, shift_timeline

FPS_CHOICES = (0.25, 1 / 3, 0.4, 0.5, 2 / 3, 1.0)  # temporal grid of 8, 6, 5, 4, 3, 2 seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="data/raw/long_omni/manifests/shift_lv_cav_full.jsonl")
    parser.add_argument("--longvale", default="data/raw/long_omni/manifests/longvale_train_pairs.jsonl")
    parser.add_argument("--chronusav", default="data/chronusav/chronusav_train_pairs.jsonl")
    parser.add_argument("--out", default="data/raw/long_omni/manifests/randfps_lv_cav_full.jsonl")
    parser.add_argument("--budget_tokens", type=int, default=38600, help="largest estimated length of the base manifest")
    parser.add_argument("--p_shift", type=float, default=0.6)
    parser.add_argument("--max_session_sec", type=float, default=1800.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    source = {}
    for path in (args.longvale, args.chronusav):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                source.setdefault(row["id"], row)

    out, stats, fps_count = [], Counter(), Counter()
    with open(args.base, encoding="utf-8") as f:
        base_ids = [json.loads(line)["id"] for line in f]
    for row_id in base_ids:
        row = copy.deepcopy(source[row_id])
        cat = category(row)
        video = row["videos"][0]
        duration = float(row["duration"])
        text_tokens = int(row["meta"].get("estimated_text_tokens", 200))
        room = (args.budget_tokens - text_tokens - AUDIO_TOKENS_PER_SEC * duration) / (VIDEO_TOKENS_PER_SEC_AT_1FPS * duration)
        allowed = [f for f in FPS_CHOICES if f <= room + 1e-9] or [FPS_CHOICES[0]]
        fps = rng.choice(allowed)
        video["fps"] = fps
        fps_count[round(fps, 3)] += 1
        row["meta"]["estimated_total_tokens_1x"] = int(duration * (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * fps)) + text_tokens
        stats[cat] += 1
        shiftable = not OTHER_TIME.search(REFERENCED.sub("", " ".join(texts(row))))
        if shiftable:
            stats[f"{cat}/shiftable"] += 1
        max_delta = args.max_session_sec - duration
        if shiftable and max_delta > 0 and rng.random() < args.p_shift:
            row["meta"]["window"] = {"start": 0.0, "end": duration, "source_duration": duration, "fps": fps}
            if shift_timeline(row, rng.uniform(0.0, max_delta)):
                stats[f"{cat}/shifted"] += 1
            else:
                del row["meta"]["window"]
        out.append(row)

    with open(args.out, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for cat in sorted({category(source[i]) for i in set(base_ids)}):
        print(f"{cat:14s} rows={stats[cat]:6d} shiftable={stats[f'{cat}/shiftable']:6d} shifted={stats[f'{cat}/shifted']:6d}")
    print("fps", dict(sorted(fps_count.items())))
    print(f"total {len(out)} rows, shifted {sum(v for k, v in stats.items() if k.endswith('/shifted'))} -> {args.out}")


if __name__ == "__main__":
    main()
