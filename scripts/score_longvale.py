"""Merge sharded LongVALE JSONL predictions and compute official grounding metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dcrope.eval_longvale import grounding_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", default=None)
    parser.add_argument("--no_official_round_iou", action="store_true")
    args = parser.parse_args()

    rows = {}
    for source in args.inputs:
        with Path(source).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rows[(str(row["video_id"]), int(row["sentence_id"]))] = row
    ordered = [rows[key] for key in sorted(rows)]
    official = grounding_metrics(
        ordered,
        official_round_iou=not args.no_official_round_iou,
        protocol="official_exact",
    )
    continuous = grounding_metrics(
        ordered,
        official_round_iou=False,
        protocol="continuous_seconds",
    )
    summary = {
        **{key: official[key] for key in ("mIoU", "R1@0.3", "R1@0.5", "R1@0.7", "n", "parsed")},
        "primary_protocol": "official_exact",
        "official_exact": official,
        "continuous_seconds": continuous,
    }
    videos = {}
    for row in ordered:
        if not row.get("error"):
            videos.setdefault(str(row["video_id"]), row)
    frames = sum(int(row.get("audio_frames", 0)) for row in videos.values())
    tokens = sum(int(row.get("audio_tokens", 0)) for row in videos.values())
    entries = sum(int(row.get("audio_cache_entries", row.get("audio_tokens", 0))) for row in videos.values())
    summary.update(
        {
            "videos": len({row["video_id"] for row in ordered}),
            "errors": sum(bool(row.get("error")) for row in ordered),
            "compression_ratio": frames / max(tokens, 1),
            "kv_compression_ratio": frames / max(entries, 1),
            "inputs": args.inputs,
        }
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
