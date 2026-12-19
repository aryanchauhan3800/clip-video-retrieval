"""Isolate query phrasing and crop weights on a single saved motion index."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import hit
from main import read_queries, search
from regions import view_prompts
from retrieval import Encoder, Index
from temporal import parse_order


def controls(index, queries, encoder):
    if index.boxes is None:
        raise ValueError("Build an index with --views motion first")
    methods = ("raw_full", "scene_only", "raw_motion", "equal_motion", "motion")
    for q in queries:
        if parse_order(q["text"]):
            # All variants keep the full-frame temporal path.
            result = search(index, [q], encoder)[0][0]
            for name in methods:
                yield dict(method=name, **result, crop="")
            continue
        raw = encoder.text(q["text"])
        scene, detail = map(encoder.text, view_prompts(q["text"]))
        variants = (
            index.vectors @ raw,
            index.vectors @ scene,
            index.scores(raw, raw),
            .5 * (index.vectors @ scene) + .5 * (index.tiles @ detail).max(axis=1),
            index.scores(scene, detail),
        )
        for name, scores in zip(methods, variants, strict=True):
            i = int(scores.argmax())
            crop = ""
            if name in ("raw_motion", "equal_motion", "motion"):
                k = int((index.tiles[i] @ (raw if name == "raw_motion" else detail)).argmax())
                crop = " ".join(map(str, index.boxes[i, k]))
            yield dict(method=name, **index.answer(q["id"], i, scores[i]), crop=crop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/stage2/controls.csv"))
    args = parser.parse_args()
    queries = read_queries(Path("results/stage2/queries.json"))
    rows = list(controls(Index.load(args.index), queries, Encoder("auto")))
    labels = {q["id"]: q for q in json.loads(Path("evaluation/stage2.json").read_text())}
    for row in rows:
        row["hit"] = int(hit(labels[row["id"]], row))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
