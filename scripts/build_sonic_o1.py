"""Convert SONIC-O1 Task 3 (temporal localization, anchor -> target) into the per-video query format of
dcrope.eval_chronusav_caption. Each 3.5-minute annotation segment becomes one entry that decodes only
[segment.start, segment.end] of the source recording (a one-segment ``segments`` timeline starting at 0).

--protocol relative (default): targets are segment-relative, which is how the experts labelled them.
--protocol absolute: the official inference protocol; the prompt states the segment's absolute range and the
  target is in full-video time, so the model must add the offset itself.

  python scripts/build_sonic_o1.py
  python scripts/build_sonic_o1.py --protocol absolute --out data/sonic_o1/sonic_o1_absolute.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWER = " Answer in the format: From X.XX seconds to Y.YY seconds."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT / "data/raw/sonic_o1"), help="local copy of vector-institute/sonic-o1")
    parser.add_argument("--protocol", choices=["relative", "absolute"], default="relative")
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--out", default=None)
    parser.add_argument("--allow_missing", action="store_true", help="write a partial file instead of failing")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out or ROOT / f"data/sonic_o1/sonic_o1_{args.protocol}.json")
    entries: dict[str, dict] = {}
    counts, missing = Counter(), Counter()
    for task_file in sorted((root / "vqa/task3_temporal_localization").glob("*.json")):
        topic = task_file.stem
        for entry in json.loads(task_file.read_text(encoding="utf-8"))["entries"]:
            video = root / "dataset/videos" / topic / f"video_{entry['video_number']}.mp4"
            if not video.is_file() or video.with_name(video.name + ".aria2").exists():
                missing[topic] += len(entry["questions"])
                continue
            start, end = float(entry["segment"]["start"]), float(entry["segment"]["end"])
            offset = 0.0 if args.protocol == "relative" else start
            header = "" if args.protocol == "relative" else (
                f"You are analyzing a video segment from {start:g}s to {end:g}s (duration: {end - start:g}s). "
            )
            key = f"{topic}/video_{entry['video_number']}@{start:g}"
            item = entries.setdefault(key, {
                "video_path": str(video),
                "segments": [{"path": str(video), "start": start, "end": end}],
                "duration": end - start,
                "fps": args.fps,
                "time_offset": 0.0,
                "tasks": [], "queries": [], "references": [], "timestamps": [], "max_new_tokens": [],
            })
            for q in entry["questions"]:
                item["tasks"].append("sonic_tl")
                item["queries"].append(header + q["question"].strip() + ANSWER)
                item["references"].append({
                    "topic": topic,
                    "video_id": entry["video_id"],
                    "question_id": q["question_id"],
                    "temporal_relation": q["temporal_relation"],
                    "requires_audio": bool(q["requires_audio"]),
                    "segment": [start, end],
                    "protocol": args.protocol,
                    "clip_max": (end - start) + offset,
                    "relative_start": round(float(q["answer"]["start_s"]) - start, 3),
                })
                item["timestamps"].append([round(float(q["answer"][k]) - start + offset, 3) for k in ("start_s", "end_s")])
                item["max_new_tokens"].append(args.max_new_tokens)
                counts[topic] += 1

    if sum(missing.values()) and not args.allow_missing:
        raise SystemExit(f"{sum(missing.values())} queries lack a fully downloaded video under {root}; not writing {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, ensure_ascii=False) + "\n", encoding="utf-8")
    for topic in sorted(counts | missing):
        print(f"{topic:40s} queries {counts[topic]:5d}  missing (no video) {missing[topic]}")
    print(f"{len(entries)} segments, {sum(counts.values())} queries ({args.protocol}) -> {out}")


if __name__ == "__main__":
    main()
