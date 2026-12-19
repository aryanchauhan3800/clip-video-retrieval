"""Offline diagnostic. Replay accepted posture clips in both directions."""

import argparse
import json
from pathlib import Path

import numpy as np

from main import read_queries, search
from retrieval import Encoder, Index
from verification import Verifier


def excerpt(index, rows):
    parts = [index.previews[index.offsets[i] : index.offsets[i + 1]] for i in rows]
    offsets = np.cumsum([0] + [len(x) for x in parts])
    times = np.abs(index.times[rows] - index.times[rows[0]])
    return Index(
        np.full(len(rows), "excerpt"),
        times,
        index.vectors[rows],
        index.fps,
        None if index.tiles is None else index.tiles[rows],
        None if index.boxes is None else index.boxes[rows],
        np.concatenate(parts),
        offsets,
    )


def run(index, queries, checks):
    encoder = Encoder("auto")
    verifier = Verifier(encoder.device)
    records = []
    for query, check in zip(queries, checks, strict=True):
        assert query["id"] == check["id"]
        if check.get("operator") not in ("transition", "straighten"):
            continue
        result = check["candidates"][-1]
        if not result["evidence"]:
            continue
        times = [e["time_s"] for e in result["evidence"]]
        rows = np.flatnonzero(
            (index.ids == result["video"])
            & (index.times >= min(times) - 1e-6)
            & (index.times <= max(times) + 1e-6)
        )
        trial = {
            "id": query["id"],
            "source": result["video"],
            "from_s": min(times),
            "to_s": max(times),
            "count": len(rows),
        }
        for label, order in (("forward", rows), ("reverse", rows[::-1])):
            q = {"id": "probe", "text": query["text"]}
            answers, _ = search(excerpt(index, order), [q], encoder, verifier=verifier)
            trial[label] = answers[0]
        records.append(trial)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--queries", default=Path("queries.json"), type=Path)
    parser.add_argument("--trace", default=Path("results/stage4/search.json"), type=Path)
    args = parser.parse_args()
    result = run(
        Index.load(args.index),
        read_queries(args.queries),
        json.loads(args.trace.read_text())["checks"],
    )
    print(json.dumps(result, indent=2))
