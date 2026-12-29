"""Turn ChronusAV train segment captions into single-turn timed QA rows in the LongVALE manifest layout.

Each video yields grounding questions (visual or audio caption -> interval, same prompts as the ChronusAV
test conversion) and captioning questions (interval -> visual or audio caption). Timestamps are rendered as
"X.XX seconds" and recorded in ``meta.used_time_map_sec`` so ``build_window_manifest.py`` can crop and
shift them. Only videos present under ``--video_root`` are emitted; videos in the LongVALE test split are
dropped.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from prepare_chronusav import ANSWER_FORMAT, SUBTASKS

CAPTION_PROMPTS = {
    "t2v": "Describe the visual content of the video from {s:.2f} seconds to {e:.2f} seconds.",
    "t2a": "Describe the audio content of the video from {s:.2f} seconds to {e:.2f} seconds.",
}
TASK_WEIGHTS = {"v2t": 0.35, "a2t": 0.35, "t2v": 0.15, "t2a": 0.15}
AUDIO_TOKENS_PER_SEC = 25.0
VIDEO_TOKENS_PER_SEC_AT_1FPS = 67.2


def seconds(stamp: str) -> float:
    h, m, s = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def build_row(video: dict, path: Path, task: str, seg: int, soft_cap: int) -> dict:
    s, e = (seconds(x) for x in video["seg_time"][seg])
    caption = (video["video_captions"] if task in ("v2t", "t2v") else video["audio_captions"])[seg].strip()
    if task in SUBTASKS:
        question = SUBTASKS[task].format(desc=caption) + ANSWER_FORMAT
        answer = f"From {s:.2f} seconds to {e:.2f} seconds."
    else:
        question, answer = CAPTION_PROMPTS[task].format(s=s, e=e), caption
    text_tokens = (len(question) + len(answer)) // 4 + 32
    duration = float(video["duration"])
    fps = 0.5 if duration * (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * 0.5) + text_tokens <= soft_cap else 0.25
    return {
        "id": f"chronusav-{task}-{video['id']}-{seg}",
        "videos": [
            {"path": str(path), "index": 0, "use_audio_in_video": True, "fps": fps, "resized_height": 224, "resized_width": 392}
        ],
        "duration": duration,
        "turns": [
            {"role": "user", "content": [{"type": "video", "index": 0}, {"type": "text", "text": question}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ],
        "meta": {
            "dataset": "ChronusAV",
            "split": "train",
            "task": task,
            "source_video_id": video["id"],
            "source_segment": seg,
            "used_time_map_sec": {"start": s, "end": e},
            "estimated_text_tokens": text_tokens,
            "estimated_total_tokens_1x": int(duration * (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * fps)) + text_tokens,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="data/chronusav/chronusAV_train.json")
    parser.add_argument("--video_root", default="data/chronusav/raw_videos/train")
    parser.add_argument("--exclude_annotations", default="data/raw/long_omni/test/LongVALE/longvale-annotations-eval.json")
    parser.add_argument("--out", default="data/chronusav/chronusav_train_pairs.jsonl")
    parser.add_argument("--per_video", type=int, default=4)
    parser.add_argument("--min_segment_sec", type=float, default=1.0)
    parser.add_argument("--soft_cap_tokens", type=int, default=28000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    videos = {p.stem: p.resolve() for p in Path(args.video_root).rglob("*.mp4")}
    excluded = set(json.loads(Path(args.exclude_annotations).read_text()))
    stats = Counter()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for video in json.loads(Path(args.annotations).read_text()):
            if video["id"] in excluded:
                stats["excluded_longvale_test"] += 1
                continue
            if video["id"] not in videos:
                stats["missing_video"] += 1
                continue
            segments = [
                i
                for i, (a, b) in enumerate(video["seg_time"])
                if seconds(b) - seconds(a) >= args.min_segment_sec
                and seconds(b) <= float(video["duration"]) + 1.0
                and video["video_captions"][i].strip()
                and video["audio_captions"][i].strip()
            ]
            if not segments:
                stats["no_segment"] += 1
                continue
            stats["videos"] += 1
            for _ in range(args.per_video):
                task = rng.choices(list(TASK_WEIGHTS), weights=list(TASK_WEIGHTS.values()))[0]
                row = build_row(video, videos[video["id"]], task, rng.choice(segments), args.soft_cap_tokens)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats[task] += 1
    print(dict(stats), "->", args.out)


if __name__ == "__main__":
    main()
