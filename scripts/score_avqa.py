"""Score audio-visual MCQ rows (Daily-Omni, WorldSense, JointAVBench) from dcrope.eval_chronusav_caption.

Accuracy (x100) overall, on the temporal subset, on the rest, per task type and per duration bucket. The letter is
taken from the start of the answer ("B", "(B)", "B. text", "Answer: B"); otherwise an answer that reproduces exactly
one option text counts as that option. Unparseable, missing and failed questions count as wrong.

  python scripts/score_avqa.py eval/daily_omni/<run> --annotations eval/daily_omni/<run>/annotations.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from score_av_grounding import load_rows

LEAD = re.compile(r"^\s*(?:the\s+)?(?:correct\s+)?(?:answer|option)?\s*(?:is)?\s*[:：]?\s*\(?([A-H])\b(?:[.):]|\s|$)",
                  re.IGNORECASE)


def parse_choice(answer: str, options: list[str]) -> str | None:
    match = LEAD.match(answer or "")
    letters = [o.split(".", 1)[0].strip("( )") for o in options]
    if match and match.group(1).upper() in letters:
        return match.group(1).upper()
    text = (answer or "").strip().lower().rstrip(".")
    hits = [l for l, o in zip(letters, options) if text and o.split(".", 1)[-1].strip().lower().rstrip(".") in text]
    return hits[0] if len(hits) == 1 else None


def accuracy(items: list[dict]) -> dict:
    return {"n": len(items), "acc": 100 * sum(x["correct"] for x in items) / len(items)} if items else {"n": 0}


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
            answer = "" if row is None or row.get("error") else row["answer"]
            pred = parse_choice(answer, ref["options"])
            items.append({"video_id": video_id, "sentence_id": index, "ref": ref, "pred": pred, "answer": answer,
                          "correct": pred == ref["answer"]})

    summary: dict = {"questions": len(items), "missing": missing, "errors": errors,
                     "unparsed": sum(x["pred"] is None for x in items) - missing - errors,
                     "overall": accuracy(items),
                     "temporal": accuracy([x for x in items if x["ref"]["temporal"]]),
                     "non_temporal": accuracy([x for x in items if not x["ref"]["temporal"]])}
    if any("state_change" in x["ref"] for x in items):
        summary["state_change"] = accuracy([x for x in items if x["ref"].get("state_change")])
    groups = defaultdict(lambda: defaultdict(list))
    for x in items:
        groups["task_type"][x["ref"]["task_type"]].append(x)
        if "duration_bucket" in x["ref"]:
            groups["duration"][x["ref"]["duration_bucket"]].append(x)
            if x["ref"]["temporal"]:
                groups["temporal_duration"][x["ref"]["duration_bucket"]].append(x)
    for field, by in groups.items():
        for value in sorted(by):
            summary[f"{field}={value}"] = accuracy(by[value])

    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8") as handle:
        for x in items:
            handle.write(json.dumps({"video_id": x["video_id"], "sentence_id": x["sentence_id"],
                                     "task_type": x["ref"]["task_type"], "gt": x["ref"]["answer"], "pred": x["pred"],
                                     "answer": x["answer"]}, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
