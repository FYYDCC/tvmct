"""noshift_lv_cav_full.jsonl plus one ChronusAV V2A or A2V row per ChronusAV training video.

Every existing row is kept unchanged and in order; the new rows are appended (training shuffles). Each new
row reuses the video entry of that video's existing rows (path, fixed fps, resize) and asks, with the
official ChronusAV question, for the audio caption of the segment whose visual caption is given (V2A) or
the reverse (A2V). Segments not yet used by the video's existing rows are preferred.

  python scripts/build_xmodal_manifest.py
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter

from build_window_manifest import AUDIO_TOKENS_PER_SEC, VIDEO_TOKENS_PER_SEC_AT_1FPS
from prepare_chronusav_train import seconds

QUESTIONS = {
    "v2a": "Can you describe the audio information of the audio segment corresponding to this visual information: < {desc} >",
    "a2v": "Can you describe the visual information of the video segment corresponding to this audio information: < {desc} >",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="data/raw/long_omni/manifests/noshift_lv_cav_full.jsonl")
    parser.add_argument("--annotations", default="data/chronusav/chronusAV_train.json")
    parser.add_argument("--out", default="data/raw/long_omni/manifests/noshift_lv_cav_xm.jsonl")
    parser.add_argument("--min_segment_sec", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    first_row, used = {}, {}
    rows = []
    with open(args.base, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows.append(line if line.endswith("\n") else line + "\n")
            meta = row["meta"]
            if meta.get("dataset") != "ChronusAV":
                continue
            vid = meta["source_video_id"]
            first_row.setdefault(vid, row)
            used.setdefault(vid, set()).add(meta["source_segment"])
    ann = {v["id"]: v for v in json.load(open(args.annotations, encoding="utf-8")) if v["id"] in first_row}
    missing = first_row.keys() - ann.keys()
    if missing:
        raise ValueError(f"{len(missing)} manifest videos absent from {args.annotations}, e.g. {sorted(missing)[:3]}")

    stats = Counter()
    with open(args.out, "w", encoding="utf-8") as out:
        out.writelines(rows)
        for vid in first_row:
            video, src = ann[vid], first_row[vid]
            duration = float(src["duration"])
            segments = [
                i for i, (a, b) in enumerate(video["seg_time"])
                if seconds(b) - seconds(a) >= args.min_segment_sec and seconds(b) <= duration + 1.0
                and video["video_captions"][i].strip() and video["audio_captions"][i].strip()
            ]
            if not segments:
                stats["no_segment"] += 1
                continue
            fresh = [i for i in segments if i not in used[vid]]
            seg = rng.choice(fresh or segments)
            task = rng.choice(("v2a", "a2v"))
            vis, aud = video["video_captions"][seg].strip(), video["audio_captions"][seg].strip()
            question = QUESTIONS[task].format(desc=vis if task == "v2a" else aud)
            answer = aud if task == "v2a" else vis
            s, e = (seconds(x) for x in video["seg_time"][seg])
            videos = copy.deepcopy(src["videos"])
            fps = videos[0]["fps"]
            text_tokens = (len(question) + len(answer)) // 4 + 32
            row = {
                "id": f"chronusav-{task}-{vid}-{seg}",
                "videos": videos,
                "duration": duration,
                "turns": [
                    {"role": "user", "content": [{"type": "video", "index": 0}, {"type": "text", "text": question}]},
                    {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                ],
                "meta": {
                    "dataset": "ChronusAV",
                    "split": "train",
                    "task": task,
                    "source_video_id": vid,
                    "source_segment": seg,
                    "segment_sec": [s, e],
                    "estimated_text_tokens": text_tokens,
                    "estimated_total_tokens_1x": int(duration * (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * fps)) + text_tokens,
                },
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[task] += 1
            stats["fresh_segment"] += bool(fresh)
    print(f"{len(rows)} base rows + {stats['v2a'] + stats['a2v']} cross-modal rows {dict(stats)} -> {args.out}")


if __name__ == "__main__":
    main()
