"""Full-recording absolute-time manifest: scaled LongVALE + ChronusAV, fixed fps, virtual timeline shifts.

Every task category is subsampled by its own fraction, spreading rows over as many recordings as possible.
A fraction of each category is placed later on a virtual timeline: tau / host positions start at delta and
every referenced "X.XX seconds" in the question and answer gains delta, so the absolute clock can only be
read from the position encoding. Rows with other time-like numbers stay unshifted so no stale time remains.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from build_window_manifest import AUDIO_TOKENS_PER_SEC, VIDEO_TOKENS_PER_SEC_AT_1FPS, shift_timeline, shift_text

GROUNDING_ANSWER = re.compile(r"From [\d.]+ seconds to [\d.]+ seconds\.")
TIMESTAMP_IN_TEXT = re.compile(r"\d+\.\d\d seconds")
REFERENCED = re.compile(r"\d+\.\d{2} ?seconds")
OTHER_TIME = re.compile(r"\b\d+(\.\d+)? ?(seconds?|secs?|s\b|minutes?)|\b\d+:\d\d\b")
FRACTIONS = {
    "bp_grounding": 2 / 3,
    "bp_captioning": 2 / 3,
    "bp_other": 2 / 3,
    "it_timed": 1 / 6,
    "it_untimed": 1 / 6,
    "cav_v2t": 2 / 3,
    "cav_a2t": 2 / 3,
    "cav_t2v": 2 / 3,
    "cav_t2a": 2 / 3,
}


def texts(row: dict) -> list[str]:
    return [p.get("text", "") for turn in row["turns"] for p in turn["content"] if p["type"] == "text"]


def category(row: dict) -> str:
    meta = row["meta"]
    if meta["dataset"] == "ChronusAV":
        return f"cav_{meta['task']}"
    if meta["task"] == "boundary_perception":
        answer = row["turns"][1]["content"][0]["text"].strip()
        question = " ".join(p.get("text", "") for p in row["turns"][0]["content"] if p["type"] == "text")
        if GROUNDING_ANSWER.fullmatch(answer):
            return "bp_grounding"
        return "bp_captioning" if TIMESTAMP_IN_TEXT.search(question) else "bp_other"
    return "it_timed" if meta.get("used_time_map_sec") else "it_untimed"


def spread_sample(rows: list[dict], k: int, rng: random.Random) -> list[dict]:
    """k rows taken round-robin over recordings so each recording contributes as evenly as possible."""
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["videos"][0]["path"]].append(row)
    pools = list(by_video.values())
    for pool in pools:
        rng.shuffle(pool)
    rng.shuffle(pools)
    picked, depth = [], 0
    while len(picked) < k:
        layer = [pool[depth] for pool in pools if len(pool) > depth]
        rng.shuffle(layer)
        picked.extend(layer[: k - len(picked)])
        depth += 1
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--longvale", default="data/raw/long_omni/manifests/longvale_train_pairs.jsonl")
    parser.add_argument("--chronusav", default="data/chronusav/chronusav_train_pairs.jsonl")
    parser.add_argument("--unreadable", default="data/raw/long_omni/audit/mix_unreadable_videos.tsv")
    parser.add_argument("--out", default="data/raw/long_omni/manifests/shift_lv_cav.jsonl")
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--p_shift", type=float, default=0.3)
    parser.add_argument("--shift_min", type=float, default=120.0)
    parser.add_argument("--shift_max", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    unreadable = {line.split("\t")[0] for line in Path(args.unreadable).read_text().splitlines() if line.strip()}
    by_cat = defaultdict(list)
    for path in (args.longvale, args.chronusav):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if any(row["videos"][0]["path"].endswith(Path(u).name) for u in unreadable if row["meta"]["dataset"] == "ChronusAV"):
                    continue
                by_cat[category(row)].append(row)

    out, stats = [], Counter()
    for cat, rows in sorted(by_cat.items()):
        picked = spread_sample(rows, round(len(rows) * FRACTIONS[cat]), rng)
        shiftable = [r for r in picked if not OTHER_TIME.search(REFERENCED.sub("", " ".join(texts(r))))]
        n_shift = min(len(shiftable), round(len(picked) * args.p_shift))
        to_shift = {id(r) for r in rng.sample(shiftable, n_shift)}
        for row in picked:
            video = row["videos"][0]
            video["fps"] = args.fps
            duration = float(row["duration"])
            text_tokens = int(row["meta"].get("estimated_text_tokens", 200))
            row["meta"]["estimated_total_tokens_1x"] = int(
                duration * (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * args.fps)
            ) + text_tokens
            if id(row) in to_shift:
                row["meta"]["window"] = {"start": 0.0, "end": duration, "source_duration": duration, "fps": args.fps}
                if shift_timeline(row, rng.uniform(args.shift_min, args.shift_max)):
                    stats[f"{cat}/shifted"] += 1
                else:
                    del row["meta"]["window"]
            stats[cat] += 1
            out.append(row)
        stats[f"{cat}/videos"] = len({r["videos"][0]["path"] for r in picked})
        stats[f"{cat}/source"] = len(rows)
    rng.shuffle(out)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for cat in sorted(by_cat):
        print(
            f"{cat:14s} source={stats[f'{cat}/source']:7d} kept={stats[cat]:6d} "
            f"videos={stats[f'{cat}/videos']:6d} shifted={stats[f'{cat}/shifted']:6d}"
        )
    print(f"total {len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
