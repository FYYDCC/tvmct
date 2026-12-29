"""Clock-decorrelation manifest: cut clips at random absolute offsets and draw fps independently of length.

A timestamped sample becomes a clip [s, s + W] that contains every referenced time with a margin; timestamps
in the question and answer stay absolute, so the model must read time from the clock (tau for DC-RoPE,
host t x 25 positions for the original RoPE) rather than count tokens from the clip start. fps is drawn per
sample and W is capped by the token budget at that fps, which decouples fps from recording length. Samples
without timestamps, or whose referenced span does not fit the budget, keep the full recording at their
original fps.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

AUDIO_TOKENS_PER_SEC = 25.0  # the full (uncompressed) training view is the worst case
VIDEO_TOKENS_PER_SEC_AT_1FPS = 67.2  # 224 x 392, measured: 16.7 tok/s at 0.25 fps, 33.6 at 0.5 fps
FPS_CHOICES = (0.25, 0.5, 1.0)
FPS_WEIGHTS = (0.3, 0.5, 0.2)
TIMESTAMP = re.compile(r"(\d+\.\d{2}) seconds")


def max_window_sec(fps: float, budget_tokens: int, text_tokens: int) -> float:
    return (budget_tokens - text_tokens) / (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * fps)


def referenced_times(row: dict) -> list[float]:
    return [float(v) for v in (row.get("meta", {}).get("used_time_map_sec") or {}).values()]


def window_row(row: dict, rng: random.Random, args, copy_index: int = 0) -> dict | None:
    times = referenced_times(row)
    if not times:
        return None
    duration = float(row["duration"])
    lo, hi = max(0.0, min(times) - args.margin), min(duration, max(times) + args.margin)
    fps = rng.choices(FPS_CHOICES, weights=FPS_WEIGHTS)[0]
    text_tokens = int(row.get("meta", {}).get("estimated_text_tokens", 200)) + 64
    w_max = min(duration, max_window_sec(fps, args.budget_tokens, text_tokens))
    w_min = max(args.min_window, hi - lo)
    if w_min > w_max:
        return None
    width = math.exp(rng.uniform(math.log(w_min), math.log(w_max)))
    start = rng.uniform(max(0.0, hi - width), min(lo, duration - width))
    end = start + width
    out = copy.deepcopy(row)
    video = out["videos"][0]
    video.update({"fps": fps, "video_start": round(start, 3), "video_end": round(end, 3)})
    out["id"] = f"{row['id']}@w{copy_index}"
    out["duration"] = round(width, 3)
    estimated = int(width * (AUDIO_TOKENS_PER_SEC + VIDEO_TOKENS_PER_SEC_AT_1FPS * fps)) + text_tokens
    out["meta"]["window"] = {
        "source_duration": duration,
        "start": round(start, 3),
        "end": round(end, 3),
        "fps": fps,
        "estimated_tokens": estimated,
    }
    out["meta"]["estimated_total_tokens_1x"] = estimated
    if rng.random() < args.p_shift and args.max_timeline_sec > end:
        shift_timeline(out, rng.uniform(0.0, args.max_timeline_sec - end))
    return out


def shift_timeline(row: dict, delta: float) -> bool:
    """Move a clip later on a virtual timeline: tau/host positions and every text timestamp shift by delta."""
    if not shift_text(row, delta):
        return False
    row["videos"][0]["time_shift"] = round(delta, 3)
    row["meta"]["window"]["time_shift"] = round(delta, 3)
    return True


def shift_text(row: dict, delta: float) -> bool:
    """Add delta to every referenced timestamp in the turns and in ``meta.used_time_map_sec``.

    Only "X.XX seconds" spans whose value is a referenced time are rewritten, so prices, speeds and other
    numbers in the captions are untouched; rows whose referenced times are not all found are left unchanged.
    """
    values = {round(v, 2) for v in referenced_times(row)}
    texts = [p for turn in row["turns"] for p in turn["content"] if p["type"] == "text"]
    found = set()

    def rewrite(match: re.Match) -> str:
        value = round(float(match.group(1)), 2)
        if value not in values:
            return match.group(0)
        found.add(value)
        return f"{value + delta:.2f} seconds"

    rewritten = [TIMESTAMP.sub(rewrite, p["text"]) for p in texts]
    if found != values:
        return False
    for piece, text in zip(texts, rewritten):
        piece["text"] = text
    row["meta"]["used_time_map_sec"] = {k: v + delta for k, v in row["meta"]["used_time_map_sec"].items()}
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/raw/long_omni/manifests/longvale_train_pairs.jsonl")
    parser.add_argument("--out", default="data/raw/long_omni/manifests/longvale_train_windowed.jsonl")
    parser.add_argument("--p_window", type=float, default=0.75)
    parser.add_argument("--margin", type=float, default=10.0, help="seconds kept around referenced times")
    parser.add_argument("--min_window", type=float, default=30.0)
    parser.add_argument("--budget_tokens", type=int, default=26000)
    parser.add_argument("--late_sec", type=float, default=300.0, help="rows referencing times past this get extra clips")
    parser.add_argument("--late_copies", type=int, default=2)
    parser.add_argument("--p_shift", type=float, default=0.3, help="fraction of clips moved later on a virtual timeline")
    parser.add_argument(
        "--max_timeline_sec",
        type=float,
        default=1300.0,
        help="latest shifted clip end; 1300 s keeps host t x 25 positions under Qwen's 32768",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    stats = Counter()
    starts, fps_hist = [], Counter()

    def record(row: dict) -> None:
        window = row["meta"]["window"]
        starts.append(window["start"] + window.get("time_shift", 0.0))
        fps_hist[window["fps"]] += 1
        stats["shifted"] += "time_shift" in window
    with open(args.src, encoding="utf-8") as src, open(args.out, "w", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            out = window_row(row, rng, args) if rng.random() < args.p_window else None
            if out is None:
                stats["kept_full" if referenced_times(row) else "kept_full_untimed"] += 1
                out = row
            else:
                stats["windowed"] += 1
                record(out)
            dst.write(json.dumps(out, ensure_ascii=False) + "\n")
            times = referenced_times(row)
            if times and max(times) > args.late_sec:
                for k in range(1, args.late_copies + 1):
                    extra = window_row(row, rng, args, copy_index=k)
                    if extra is not None:
                        stats["late_extra"] += 1
                        record(extra)
                        dst.write(json.dumps(extra, ensure_ascii=False) + "\n")
    starts.sort()
    q = lambda p: starts[int(p * (len(starts) - 1))] if starts else 0.0
    print(dict(stats), "window fps:", dict(fps_hist))
    print(f"timeline start seconds p10={q(.1):.0f} p50={q(.5):.0f} p90={q(.9):.0f} max={q(1):.0f} -> {args.out}")


if __name__ == "__main__":
    main()
