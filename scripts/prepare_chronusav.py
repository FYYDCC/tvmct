"""Convert ChronusAV V2T/A2T test queries into the LongVALE annotation layout.

Both subtasks share one target segment per video, so each video carries two
queries (sentence 0 = visual description, sentence 1 = audio description) that
reuse one encoded audio-video prefix.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av

DESCRIPTION = re.compile(r"<\s*(.*?)\s*>", re.S)
TARGET = re.compile(r"\{(\d+\.?\d*)\}")
ANSWER_FORMAT = "Answer in the format: From X.XX seconds to Y.YY seconds."
SUBTASKS = {
    "v2t": "At which time interval in the video does the following visual content appear: \"{desc}\"? ",
    "a2t": "At which time interval in the video can we hear the following audio content: \"{desc}\"? ",
}


def probe_duration(path: Path) -> float:
    with av.open(str(path)) as container:
        if container.duration is None:
            raise ValueError(f"{path}: container has no duration")
        return container.duration / av.time_base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chronus_test_dir", default="data/chronusav/test")
    parser.add_argument("--video_root", default="data/chronusav/raw_videos/test/test")
    parser.add_argument("--out", default="data/chronusav/chronusav_fps05_grounding.json")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    per_task = {
        task: json.loads((Path(args.chronus_test_dir) / f"{task}_openqa.json").read_text(encoding="utf-8"))
        for task in SUBTASKS
    }
    ids = [row["id"] for row in per_task["v2t"]]
    if ids != [row["id"] for row in per_task["a2t"]] or len(set(ids)) != len(ids):
        raise ValueError("V2T and A2T must list the same unique videos in the same order")

    paths = {vid: Path(args.video_root) / f"{vid}.mp4" for vid in ids}
    missing = [vid for vid, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos missing, first: {missing[:5]}")
    with ThreadPoolExecutor(args.workers) as pool:
        durations = dict(zip(ids, pool.map(lambda vid: probe_duration(paths[vid]), ids)))

    annotations = {}
    for index, vid in enumerate(ids):
        sentences, queries, timestamps = [], [], []
        for task, template in SUBTASKS.items():
            row = per_task[task][index]
            desc = DESCRIPTION.search(row["question"]).group(1)
            target = [float(v) for v in TARGET.findall(row["conversations"][1]["value"])]
            if len(target) != 2 or not target[0] < target[1]:
                raise ValueError(f"bad target for {vid}/{task}: {target}")
            sentences.append(desc)
            queries.append(template.format(desc=desc) + ANSWER_FORMAT)
            timestamps.append(target)
        if timestamps[0] != timestamps[1]:
            raise ValueError(f"{vid}: V2T and A2T targets differ")
        annotations[vid] = {
            "duration": durations[vid],
            "fps": 0.5,
            "sentences": sentences,
            "queries": queries,
            "timestamps": timestamps,
            "subtasks": list(SUBTASKS),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(annotations, ensure_ascii=False), encoding="utf-8")
    late = sum(ts[0][1] > d["duration"] + 1.0 for d, ts in ((a, a["timestamps"]) for a in annotations.values()))
    values = sorted(a["duration"] for a in annotations.values())
    print(f"wrote {len(annotations)} videos to {out}; duration p50={values[len(values)//2]:.0f}s "
          f"max={values[-1]:.0f}s; targets past video end: {late}")


if __name__ == "__main__":
    main()
