"""Score ChronusAV description outputs per task with the metrics of Chronus inference/cal_caption.py.

BLEU4 / METEOR / ROUGE_L / CIDEr (pycocoevalcap, PTB tokenizer; METEOR needs java), one reference per query,
reported x100. Errored or missing rows count as empty predictions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


def caption_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    tokenizer = PTBTokenizer()
    pds = tokenizer.tokenize({i: [{"caption": p}] for i, p in enumerate(predictions)})
    gts = tokenizer.tokenize({i: [{"caption": r}] for i, r in enumerate(references)})
    out = {}
    for name, scorer in (("BLEU4", Bleu(4)), ("METEOR", Meteor()), ("ROUGE_L", Rouge()), ("CIDEr", Cider())):
        score, _ = scorer.compute_score(gts, pds)
        out[name] = 100.0 * (score[3] if name == "BLEU4" else score)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", default=None, help="comma-separated tasks to score (default: all)")
    args = parser.parse_args()
    keep = set(args.tasks.split(",")) if args.tasks else None

    rows = {}
    for path in args.inputs:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                key = (row["video_id"], int(row["sentence_id"]))
                if key not in rows or not row.get("error"):
                    rows[key] = row
    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    by_task: dict[str, tuple[list[str], list[str]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for vid, a in annotations.items():
        for index, task in enumerate(a["tasks"]):
            if keep is not None and task not in keep:
                continue
            row = rows.get((vid, index))
            preds, refs = by_task.setdefault(task, ([], []))
            c = counts.setdefault(task, {"n": 0, "missing": 0, "errors": 0, "truncated": 0})
            c["n"] += 1
            if row is None:
                c["missing"] += 1
            elif row.get("error"):
                c["errors"] += 1
            elif row.get("stop_reason") == "max_new_tokens":
                c["truncated"] += 1
            preds.append(row["answer"] if row and not row.get("error") else "")
            refs.append(a["references"][index])
    summary = {task: {**caption_metrics(*by_task[task]), **counts[task]} for task in by_task}
    summary["annotations"] = args.annotations
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
