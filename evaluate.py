"""Compare retrieval strategies on the same saved indexes and human time windows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from main import read_queries, search
from retrieval import Encoder, Index

PAIRS = (("T01", "T02"), ("T03", "T04"), ("T08", "T09"))


def hit(label, answer):
    return (label["video"] == answer["video_id"]
            and any(lo <= answer["time_s"] < hi for lo, hi in label["windows"]))


def evaluate(index, labels, encoder, mode):
    # Only IDs and text pass into retrieval. Score against labels after prediction.
    queries = [dict(id=q["id"], text=q["text"]) for q in labels]
    trace = []
    answers, _ = search(index, queries, encoder, mode, trace)
    fallback_ids = {t["id"] for t in trace if t["fallback"]}
    rows = []
    for label, answer in zip(labels, answers, strict=True):
        assert label["id"] == answer["id"]
        rows.append(dict(fps=index.fps, mode=mode, **answer,
                         hit=int(hit(label, answer)), fallback=int(answer["id"] in fallback_ids)))
    hits = {r["id"]: r["hit"] for r in rows}
    totals = dict(fps=index.fps, mode=mode, hits=sum(hits.values()),
                  scenes=sum(h for key, h in hits.items() if key.startswith("S")),
                  order=sum(h for key, h in hits.items() if key.startswith("T")),
                  pairs=sum(hits[a] and hits[b] for a, b in PAIRS),
                  fallbacks=len(fallback_ids))
    return rows, totals


def repeat_target_check(index, encoder):
    """Copy the walking segment to the beginning so both orders have valid answers.

    Use the saved real embeddings twice. This synthetic timeline is a diagnostic
    and is excluded from the 20-query results and the supplied answers.
    """
    queries = read_queries(Path("results/order-queries.json"))
    rows = np.flatnonzero(index.ids == "V2")
    tail = rows[-len(rows) // 5:]
    order = np.concatenate([tail, rows])
    replay = Index(np.repeat("replay", len(order)), np.arange(len(order)) / index.fps,
                   index.vectors[order], index.fps)
    report = {}
    for mode in ("action", "temporal"):
        trace = []
        answers, _ = search(replay, queries, encoder, mode, trace)
        report[mode] = dict(answers=answers, checks=trace)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexes", type=Path, default=Path("index/rates"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    labels = read_queries(Path("evaluation/windows.json"))
    official = read_queries(Path("evaluation/stage1-queries.json"))
    encoder = Encoder("auto")
    details = []
    runs = []
    for fps in (1, 2, 4):
        index = Index.load(args.indexes / str(fps))
        timing = json.loads((args.indexes / f"{fps}.json").read_text())
        assert index.fps == fps == timing["fps"]
        assert timing["frames"] == len(index.ids)
        report = dict(index=timing, comparisons=[])
        for mode in ("full", "action", "temporal"):
            rows, totals = evaluate(index, labels, encoder, mode)
            print(totals, flush=True)
            details.extend(rows)
            report["comparisons"].append(totals)
        trace = []
        report["supplied"], _ = search(index, official, encoder, trace=trace)
        report["order_checks"] = trace
        if fps == 2:
            report["replay"] = repeat_target_check(index, encoder)
        runs.append(report)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(runs, indent=2) + "\n")
    with (args.out / "predictions.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(details[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(details)


if __name__ == "__main__":
    main()
