"""Convert audio-visual multiple-choice benchmarks with temporal subtasks into dcrope.eval_chronusav_caption
annotations (one entry per video, queries share the encoded prefix). Every question is kept so the full-set
accuracy can show that non-temporal ability is preserved; ``references.temporal`` marks the temporal subset.

  daily_omni    liarliar/Daily-Omni: 1197 MCQ / 684 videos (30 s, 60 s); temporal = Event Sequence, AV Event Alignment
  worldsense    honglyhly/WorldSense: 3172 MCQ / 1662 videos; temporal = Temporal Localization, Event Sorting,
                Temporal Prediction (state changes reported as a second group)
  jointavbench  WayneZENG/JointAVBench questions + OmniEvalKit per-question clips: 2853 MCQ; temporal = STL, PTG, MPO.
                The raw options always list the correct answer last (D), so this order is unusable for scoring.
  jointavbench_shuf  same questions with the options shuffled by a fixed per-qid seed (the set to evaluate)

  python scripts/build_avqa.py daily_omni
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = "Answer with the option's letter from the given choices directly."
LETTERS = "ABCDEFGH"
TEMPORAL = {
    "daily_omni": {"Event Sequence", "AV Event Alignment"},
    "worldsense": {"Temporal Localization", "Event Sorting", "Temporal Prediction"},
    "jointavbench": {"STL", "PTG", "MPO"},
    "jointavbench_shuf": {"STL", "PTG", "MPO"},
}
STATE_CHANGE = {"Audio Change", "Emotion Change", "Object State Change"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
DEFAULT_ROOTS = {name: ROOT / "data/raw" / name.removesuffix("_shuf") for name in TEMPORAL}


def index_videos(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.suffix.lower() in VIDEO_SUFFIXES and not path.with_name(path.name + ".aria2").exists():
            found.setdefault(path.stem, path)
            found.setdefault(re.sub(r"_video$", "", path.stem), path)
    return found


def lettered(options: list[str]) -> list[str]:
    out = []
    for letter, text in zip(LETTERS, options):
        text = str(text).strip()
        out.append(text if re.match(rf"^\(?{letter}[.):]\s", text) else f"{letter}. {text}")
    return out


def prompt(question: str, options: list[str]) -> str:
    return question.strip() + "\n" + "\n".join(options) + "\n" + INSTRUCTION


def daily_omni(root: Path):
    for x in json.loads((root / "qa.json").read_text(encoding="utf-8")):
        yield x["video_id"], x["Question"], lettered(x["Choice"]), x["Answer"].strip()[0], x["Type"], {
            "duration_bucket": x["video_duration"], "category": x["video_category"]}


def worldsense(root: Path):
    for video in json.loads((root / "worldsense_qa.json").read_text(encoding="utf-8")).values():
        for q in video.values():
            if isinstance(q, dict) and "task_type" in q:
                yield video["video_id"], q["question"], lettered(q["candidates"]), q["answer"].strip()[0], \
                    q["task_type"], {"duration_bucket": video["duration"], "domain": video["domain"],
                                     "task_domain": q.get("task_domain"), "state_change": q["task_type"] in STATE_CHANGE}


def jointavbench(root: Path, shuffle: bool = False):
    for x in json.loads((root / "jointavbench.json").read_text(encoding="utf-8")):
        options = list(x["options"] if isinstance(x["options"], list) else ast.literal_eval(x["options"]))
        if shuffle:
            random.Random(f"jointavbench:{x['qid']}").shuffle(options)
        if options.count(x["correct_answer"]) != 1:
            raise SystemExit(f"{x['qid']}: correct answer not uniquely among the options")
        start, end = json.loads(x["segment_timestamp"]) if isinstance(x["segment_timestamp"], str) \
            else x["segment_timestamp"]
        yield x["qid"], x["question"], lettered(options), LETTERS[options.index(x["correct_answer"])], x["task"], {
            "source_video": x["video_name"], "segment": [start, end], "clip_seconds": end - start}


READERS = {"daily_omni": daily_omni, "worldsense": worldsense, "jointavbench": jointavbench,
           "jointavbench_shuf": lambda root: jointavbench(root, shuffle=True)}


def probe_duration(path: Path) -> float:
    import av

    with av.open(str(path)) as container:
        if container.duration:
            return container.duration / 1e6
        stream = container.streams.video[0]
        return float(stream.duration * stream.time_base)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", choices=sorted(READERS))
    parser.add_argument("--root", default=None, help="annotation + video directory (default data/raw/<bench>)")
    parser.add_argument("--video_root", default=None, help="default <root>/videos")
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--out", default=None, help="default data/avqa/<bench>.json")
    parser.add_argument("--allow_missing", action="store_true", help="write a partial file instead of failing")
    args = parser.parse_args()

    root = Path(args.root) if args.root else DEFAULT_ROOTS[args.bench]
    videos = index_videos(Path(args.video_root) if args.video_root else root / "videos")
    entries: dict[str, dict] = {}
    counts, tasks = Counter(), Counter()
    for video_id, question, options, answer, task, extra in READERS[args.bench](root):
        if answer not in LETTERS[: len(options)]:
            raise SystemExit(f"{video_id}: answer {answer!r} outside {len(options)} options")
        path = videos.get(video_id)
        if path is None:
            counts["missing"] += 1
            continue
        if video_id not in entries:
            entries[video_id] = {"video_path": str(path.resolve()), "duration": probe_duration(path), "fps": args.fps,
                                 "time_offset": 0.0, "tasks": [], "queries": [], "references": [], "timestamps": [],
                                 "max_new_tokens": []}
        entry = entries[video_id]
        temporal = task in TEMPORAL[args.bench]
        entry["tasks"].append(f"{args.bench}_mcq")
        entry["queries"].append(prompt(question, options))
        entry["references"].append({"bench": args.bench, "task_type": task, "temporal": temporal, "answer": answer,
                                    "options": options, **extra})
        entry["timestamps"].append(None)
        entry["max_new_tokens"].append(args.max_new_tokens)
        counts["queries"] += 1
        counts["temporal"] += temporal
        tasks[task] += 1

    if counts["missing"] and not args.allow_missing:
        raise SystemExit(f"{counts['missing']} questions lack a video under {root}; not writing")
    out = Path(args.out) if args.out else ROOT / "data/avqa" / f"{args.bench}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.bench}: {len(entries)} videos, {counts['queries']} questions ({counts['temporal']} temporal), "
          f"{counts['missing']} without video -> {out}")
    print(dict(tasks.most_common()))


if __name__ == "__main__":
    main()
