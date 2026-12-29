"""Score SONIC-O1 Task 3 and UnAV-100 grounding rows from dcrope.eval_chronusav_caption.

Metrics follow SONIC-O1 Appendix E.3: tIoU, mIoU, R@{0.3,0.5,0.7} (x100) and MAE (seconds; start, end, mean
of the two, over parsed answers). Unparseable answers and failed queries score IoU 0. A query with several
ground-truth instances (UnAV-100) is scored against its best-overlapping instance. SONIC-O1 headline numbers
are macro-averaged over the 13 topics as in the paper; micro averages are reported alongside.

  python scripts/score_av_grounding.py eval/sonic_o1/<run> --annotations eval/sonic_o1/<run>/annotations.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcrope.eval_longvale import parse_interval, temporal_iou  # noqa: E402

THRESHOLDS = (0.3, 0.5, 0.7)


def load_rows(run_dir: Path) -> dict[tuple[str, int], dict]:
    rows: dict[tuple[str, int], dict] = {}
    for path in sorted(glob.glob(str(run_dir / "shard_*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                key = (row["video_id"], int(row["sentence_id"]))
                if row.get("error") and key in rows and not rows[key].get("error"):
                    continue
                rows[key] = row
    return rows


def aggregate(items: list[dict]) -> dict:
    n = len(items)
    if not n:
        return {"n": 0}
    parsed = [x for x in items if x["pred"] is not None]
    out = {"n": n, "mIoU": 100 * sum(x["iou"] for x in items) / n}
    for t in THRESHOLDS:
        out[f"R@{t}"] = 100 * sum(x["iou"] >= t for x in items) / n
    out["parsed"] = len(parsed)
    if parsed:
        out["MAE_start"] = sum(abs(x["pred"][0] - x["gt"][0]) for x in parsed) / len(parsed)
        out["MAE_end"] = sum(abs(x["pred"][1] - x["gt"][1]) for x in parsed) / len(parsed)
        out["MAE_avg"] = (out["MAE_start"] + out["MAE_end"]) / 2
    return out


def macro(groups: dict[str, list[dict]]) -> dict:
    parts = [aggregate(v) for v in groups.values() if v]
    keys = ["mIoU"] + [f"R@{t}" for t in THRESHOLDS]
    return {"topics": len(parts), **{k: sum(p[k] for p in parts) / len(parts) for k in keys}}


def start_bin(seconds: float) -> str:
    return "<60" if seconds < 60 else "60-120" if seconds < 120 else "120-180" if seconds < 180 else ">=180"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--annotations", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    rows = load_rows(run_dir)
    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    items, missing, errors = [], 0, 0
    for video_id, entry in annotations.items():
        for index, ref in enumerate(entry["references"]):
            row = rows.get((video_id, index))
            missing += row is None
            errors += bool(row is not None and row.get("error"))
            clip_max = float(ref.get("clip_max", entry["duration"]))
            pred = None
            if row is not None and not row.get("error"):
                pred = parse_interval(row["answer"], clip_max)
            candidates = ref.get("instances") or [entry["timestamps"][index]]
            ious = [temporal_iou(pred, gt) for gt in candidates]
            best = max(range(len(candidates)), key=lambda k: ious[k])
            items.append({"video_id": video_id, "sentence_id": index, "task": entry["tasks"][index], "ref": ref,
                          "pred": pred, "gt": [float(v) for v in candidates[best]], "iou": ious[best],
                          "answer": None if row is None else row.get("answer")})

    summary: dict = {"queries": len(items), "missing": missing, "errors": errors,
                     "unparsed": sum(x["pred"] is None for x in items) - missing - errors,
                     "overall": aggregate(items)}
    tasks = {x["task"] for x in items}
    if "sonic_tl" in tasks:
        by = defaultdict(lambda: defaultdict(list))
        for x in items:
            r = x["ref"]
            by["topic"][r["topic"]].append(x)
            by["requires_audio"][str(r["requires_audio"])].append(x)
            by["temporal_relation"][r["temporal_relation"]].append(x)
            by["relative_start"][start_bin(r["relative_start"])].append(x)
        summary["macro_over_topics"] = macro(by["topic"])
        for field, groups in by.items():
            for value in sorted(groups):
                summary[f"{field}={value}"] = aggregate(groups[value])
    if "unav_tg" in tasks:
        def subset(name, keep):
            summary[name] = aggregate([x for x in items if keep(x["ref"])])
        subset("single_instance", lambda r: r["n_instances"] == 1)
        subset("multi_instance", lambda r: r["n_instances"] > 1)
        subset("partial_events", lambda r: not r["covers_video"])
        subset("single_partial", lambda r: r["n_instances"] == 1 and not r["covers_video"])
        subset("covers_video", lambda r: r["covers_video"])

    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8") as handle:
        for x in items:
            handle.write(json.dumps({k: x[k] for k in ("video_id", "sentence_id", "pred", "gt", "iou", "answer")},
                                    ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
