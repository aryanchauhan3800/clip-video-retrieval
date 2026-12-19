"""Audit saved results and optionally run the isolated, renamed-index test."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from main import read_queries
from markers import load_markers
from retrieval import Index
from speed_study import ROOT, STUDY, data


def isolated_search(index, queries, reference, *, shift=0.0):
    """Give a separate process runtime code, new IDs, the saved index and queries."""
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for module in ("main", "retrieval", "regions", "temporal", "verification", "grounding", "competition", "relations", "interactions"):
            shutil.copyfile(module+".py", folder/(module+".py"))
        shutil.copyfile("coco_labels.txt", folder/"coco_labels.txt")
        renamed = [{"id": f"example-{i}", "text": q["text"]}
                   for i, q in enumerate(reversed(queries))]
        ids = {key: f"clip-{i}" for i, key in enumerate(sorted(set(index.ids), reverse=True))}
        index.ids = np.array([ids[old] for old in index.ids])
        index.times = index.times + shift
        index.save(folder/"cache")
        (folder/"other.json").write_text(json.dumps(renamed))
        subprocess.run([sys.executable, "main.py", "search", "--index", "cache", "--queries",
                        "other.json", "--out", "actual.json"], cwd=folder, check=True,
                       env={**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1"},
                       stderr=subprocess.PIPE)
        actual = data(folder/"actual.json")
        for q, answer, ret in zip(renamed, reversed(reference), actual, strict=True):
            expected = dict(answer, id=q["id"])
            if "video_id" in expected:
                expected["video_id"] = ids[answer["video_id"]]
                expected["time_s"] = round(answer["time_s"] + shift, 6)
            assert expected == ret, (expected, ret)
        print(f"Matched {len(actual)} after renaming, reversing and shifting by {shift:g} s, without videos or labels.")


def audit():
    given = read_queries(ROOT/"queries.json")
    reference = data(ROOT/"answers.json")
    stats = data(STUDY/"paired.json")["timings"]
    for name, file in (("always", ROOT/"baseline/answers.json"),
                       ("original", ROOT/"original/answers.json"), ("optimized", ROOT/"fast/answers.json")):
        assert stats[name]["answers"] == data(file)
    assert data(STUDY/"cpu-answers.json") == data(ROOT/"fast/answers.json")
    assert data(STUDY/"object-cpu-answers.json") == reference
    assert data(STUDY/"objects-paired.json")["timings"]["safe"]["answers"] == reference
    for root, queries, answers in ((ROOT, given, reference),
            (ROOT/"audit", read_queries(Path("evaluation/audit-queries.json")),
             data(ROOT/"audit/answers.json")),
            (ROOT/"dev", read_queries(Path("evaluation/fresh-queries.json")),
             data(ROOT/"dev/answers.json")),
            (ROOT/"fresh", read_queries(Path("evaluation/fresh-queries.json")),
             data(ROOT/"fresh/answers.json"))):
        load_markers(root/"locations.json", queries, answers)
        stats = data(root/"search.json")
        trace = stats["checks"]
        for q, a, r in zip(queries, answers, trace, strict=True):
            assert a["id"] == q["id"] == r["id"]
            if stats["rule"].get("require_object"):
                winners = [c for c in r["candidates"] if c["reason"] == "pass"]
                assert bool(winners) == (a["status"] == "FOUND")
                if winners and winners[0]["object_required"]:
                    assert winners[0]["checked"] and winners[0]["boxes"]
            assert r["detector_calls"] <= stats["rule"]["box_budget"]
            assert a["status"] in {"FOUND", "NOT_FOUND"}
            assert set(a) == ({"id", "status"} if a["status"]=="NOT_FOUND"
                              else {"id", "status", "score", "video_id", "time_s"})
    print("Benchmark answers, CPU results, marker alignment, query IDs and JSON fields checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="Also run search in a temporary folder")
    parser.add_argument("--shift", type=float, default=0., help="Translate index timestamps for an isolated test")
    args = parser.parse_args()
    audit()
    if args.index:
        isolated_search(Index.load(args.index), read_queries(Path("queries.json")), data("answers.json"), shift=args.shift)
