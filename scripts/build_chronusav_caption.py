"""ChronusAV T2V/T2A/V2A/A2V test queries in the per-video layout read by dcrope.eval_chronusav_caption.

Use the same videos as the 0.5 fps grounding set. T2V/T2A prompts use the training phrasing
("X.XX seconds"); V2A/A2V use the official question.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TARGET = re.compile(r"second\{(\d+\.?\d*)\}")
TIMED = {
    "t2v": "Describe the visual content of the video from {s:.2f} seconds to {e:.2f} seconds.",
    "t2a": "Describe the audio content of the video from {s:.2f} seconds to {e:.2f} seconds.",
}
MAX_NEW_TOKENS = {"t2v": 128, "a2v": 128, "t2a": 512, "v2a": 512}


def build(per_task: dict[str, list[dict]], grounding: dict, tasks: list[str], fps: float) -> dict:
    out = {}
    for vid, g in grounding.items():
        delta = float(g.get("time_offset", 0.0))
        entry = {"duration": g["duration"], "fps": fps, "tasks": [], "queries": [], "references": [],
                 "timestamps": [], "max_new_tokens": []}
        if delta:
            entry["time_offset"] = delta
        for task in tasks:
            row = per_task[task][vid]
            if task in TIMED:
                s, e = (float(x) for x in TARGET.findall(row["question"]))
                stamp = [s + delta, e + delta]
                query = TIMED[task].format(s=stamp[0], e=stamp[1])
            else:
                stamp, query = None, row["question"].strip()
            entry["tasks"].append(task)
            entry["queries"].append(query)
            entry["references"].append(row["conversations"][1]["value"].strip())
            entry["timestamps"].append(stamp)
            entry["max_new_tokens"].append(MAX_NEW_TOKENS[task])
        out[vid] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chronus_test_dir", default="data/chronusav/test")
    parser.add_argument("--data_dir", default="data/chronusav")
    parser.add_argument("--fps", type=float, default=0.5)
    args = parser.parse_args()

    data = Path(args.data_dir)
    per_task = {}
    for task in MAX_NEW_TOKENS:
        rows = json.loads((Path(args.chronus_test_dir) / f"{task}_openqa.json").read_text(encoding="utf-8"))
        per_task[task] = {row["id"]: row for row in rows}
        if len(per_task[task]) != len(rows):
            raise ValueError(f"{task}: duplicate video ids")
    grounding = json.loads((data / "chronusav_fps05_grounding.json").read_text(encoding="utf-8"))
    tasks = ["t2v", "t2a", "v2a", "a2v"]
    missing = [vid for task in tasks for vid in grounding if vid not in per_task[task]]
    if missing:
        raise ValueError(f"{len(missing)} grounding videos lack caption queries, first {missing[:3]}")
    out = build(per_task, grounding, tasks, args.fps)
    path = data / "chronusav_fps05_caption.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{path}: {len(out)} videos, {sum(len(v['tasks']) for v in out.values())} queries")


if __name__ == "__main__":
    main()
