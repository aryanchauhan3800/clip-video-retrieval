"""Offline only. Compare saved predictions, without exposing review data to search."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import hit
from verification import Rule, shortlist


def load(path):
    return Path(path).read_text(encoding="utf-8")


def judge(label, answer):
    if label["video"] is None:
        return "correct rejection" if answer["status"] == "NOT_FOUND" else "false match"
    if answer["status"] == "NOT_FOUND":
        return "lost positive"
    return "in window" if hit(label, answer) else "outside window"


def metrics(labels, answers):
    grades = [judge(y, a) for y, a in zip(labels, answers, strict=True)]
    absent = sum(y["video"] is None for y in labels)
    return dict(positive=len(labels)-absent, absent=absent,
                rejected_false=grades.count("correct rejection"),
                rejected_real=grades.count("lost positive"),
                timed_hits=grades.count("in window"),
                correct=grades.count("in window")+grades.count("correct rejection"))


def fit_cutoff(scores, present):
    scores, present = np.asarray(scores), np.asarray(present, dtype=bool)
    if not present.any() or present.all():
        raise ValueError("Calibration must include both classes")
    def objective(cut):
        keep = scores >= cut
        # Balanced accuracy times twice the product of the class sizes.
        tp, tn = keep[present].sum(), (~keep[~present]).sum()
        return tp*(~present).sum() + tn*present.sum(), tp, -cut
    return float(max([*scores, np.nextafter(max(scores), np.inf)], key=objective))


def masked(answers, keep):
    return [a if k else {"id": a["id"], "status": "NOT_FOUND"}
            for a, k in zip(answers, keep, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, default=Path("answers.json"))
    parser.add_argument("--folder", type=Path, default=Path("results/stage3"))
    args = parser.parse_args()
    root = args.folder
    setup = json.loads(load("evaluation/stage3.json"))
    labels = json.loads(load("evaluation/stage2.json")) + setup["additional_labels"]
    before = json.loads(load(root / "baseline/answers.json"))
    after = json.loads(load(args.answers))
    checks = json.loads(load(root / "search.json"))["checks"]
    cal = set(setup["calibration"])
    keys = [y["id"] for y in labels]
    for data in (before, after, checks):
        if [a["id"] for a in data] != keys:
            raise ValueError("All comparisons need the same IDs and order")
    for a, b, check in zip(before, after, checks):
        expected = {"id", "status"} if b["status"] == "NOT_FOUND" else set(a)
        assert set(b) == expected and b["status"] in {"FOUND", "NOT_FOUND"}
        top = check["candidates"][0]
        assert (top["video"], top["time"], top["score"]) == (a["video_id"], a["time_s"], a["score"])
    subsets = dict(calibration=[i for i, k in enumerate(keys) if k in cal],
                   evaluation=[i for i, k in enumerate(keys) if k not in cal],
                   all=list(range(len(keys))))
    methods = {"always": before}
    cutoffs = {}
    for feature in ("peak", "z"):
        ci = subsets["calibration"]
        cutoff = fit_cutoff([checks[i][feature] for i in ci], [labels[i]["video"] is not None for i in ci])
        cutoffs[feature] = cutoff
        methods[feature] = masked(before, [r[feature] >= cutoff for r in checks])
    methods["verified"] = after
    summary = {"cutoffs": cutoffs}
    for name, group in subsets.items():
        summary[name] = {m: metrics([labels[i] for i in group], [answers[i] for i in group])
                         for m, answers in methods.items()}
    # Use the full detector trace to replay the live budget on calibration only.
    evidence = json.loads(load(root / "study/full.json"))["checks"]
    full = [r for r in evidence if r["id"] in cal]
    assert [r["id"] for r in full] == [keys[i] for i in subsets["calibration"]]
    (root/"calibration.json").write_text(json.dumps(full, indent=2)+"\n")
    tests = {}
    for method in ("gap_only", "ignore_color", "ignore_neighbor", "verified"):
        rejected = []
        for r in full:
            candidates = r["candidates"]
            if method == "gap_only":
                passed = any(c["gap"] <= Rule().max_gap for c in candidates)
            else:
                colors = r["subject"]["colors"] if method != "ignore_color" else ()
                if method == "ignore_neighbor":
                    candidates = [dict(c, neighbor_supported=True) for c in candidates]
                winner, _ = shortlist(candidates, colors, Rule(), lambda i: candidates[i]["boxes"])
                passed = winner is not None
            if not passed:
                rejected.append(r["id"])
        tests[method] = rejected
    summary["calibration_rejections"] = tests
    (root / "metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
    with (root / "comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["id", "split", "present", "stage2_video", "stage2_time", "stage2_score",
                         "stage2_review", "peak_status", "z_status", "stage3_status", "stage3_video",
                         "stage3_time", "stage3_score", "stage3_review", "subject", "reasons"])
        for y, a, b, r, p, z in zip(labels, before, after, checks, methods["peak"], methods["z"]):
            reasons = [c["reason"] for c in r["candidates"]]
            writer.writerow([y["id"], "cal" if y["id"] in cal else "eval", y["video"] is not None,
                             a["video_id"], a["time_s"], a["score"], judge(y, a),
                             p["status"], z["status"], b["status"], b.get("video_id"),
                             b.get("time_s"), b.get("score"), judge(y, b), r["subject"]["noun"],
                             " / ".join(reasons)])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
