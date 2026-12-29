"""Convert the UnAV-100 test split (dense audio-visual event localization) into single-interval grounding
queries for dcrope.eval_chronusav_caption: one query per (video, event label), whose ground truth is every
annotated instance of that label in the video (scored against the best-matching instance).

  python scripts/build_unav100.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANSWER = " Answer in the format: From X.XX seconds to Y.YY seconds."


def query_prompt(label: str) -> str:
    return f'At which time interval in the video can we see and hear the event "{label}"?' + ANSWER


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default=str(ROOT / "data/raw/unav100/data/test.parquet"))
    parser.add_argument("--video_root", default=str(ROOT / "data/raw/unav100/videos"))
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--out", default=str(ROOT / "data/unav100/unav100_test.json"))
    parser.add_argument("--allow_missing", action="store_true", help="write a partial file instead of failing")
    args = parser.parse_args()

    table = pd.read_parquet(args.annotations)
    available = {p.stem for p in Path(args.video_root).rglob("*") if p.suffix.lower() in {".mp4", ".mkv", ".webm"}}
    instances: dict[tuple[str, str], list[list[float]]] = defaultdict(list)
    durations: dict[str, float] = {}
    for row in table.itertuples(index=False):
        instances[(row.video_id, row.event_label)].append([float(row.timestamp[0]), float(row.timestamp[1])])
        durations[row.video_id] = float(row.duration)

    entries: dict[str, dict] = {}
    counts = Counter()
    for (video_id, label), spans in sorted(instances.items()):
        if video_id not in available:
            counts["missing"] += 1
            continue
        duration = durations[video_id]
        entry = entries.setdefault(video_id, {
            "duration": duration, "fps": args.fps, "time_offset": 0.0,
            "tasks": [], "queries": [], "references": [], "timestamps": [], "max_new_tokens": [],
        })
        spans = sorted(spans)
        covers_video = any(e - s >= 0.95 * duration for s, e in spans)
        entry["tasks"].append("unav_tg")
        entry["queries"].append(query_prompt(label))
        entry["references"].append({"label": label, "instances": spans, "n_instances": len(spans),
                                    "covers_video": covers_video})
        entry["timestamps"].append(spans[0])
        entry["max_new_tokens"].append(args.max_new_tokens)
        counts["queries"] += 1
        counts["multi_instance"] += len(spans) > 1
        counts["covers_video"] += covers_video

    if counts["missing"] and not args.allow_missing:
        raise SystemExit(f"{counts['missing']} (video, label) pairs lack a video under {args.video_root}; not writing")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(entries)} videos, {counts['queries']} queries ({counts['multi_instance']} multi-instance, "
          f"{counts['covers_video']} covering >=95% of the video), {counts['missing']} pairs without video -> {out}")


if __name__ == "__main__":
    main()
