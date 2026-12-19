"""Score two extra sets after inference. Their labels include the last sampled time."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results/stage4/generalization"


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def grade(label, prediction):
    if prediction["id"] != label["id"]:
        raise ValueError("Query and prediction order differ")
    if prediction["status"] == "NOT_FOUND":
        return "correct rejection" if label["video"] is None else "missed match"
    if prediction["status"] != "FOUND":
        raise ValueError(prediction)
    if label["video"] is None:
        return "false match"
    if prediction["video_id"] != label["video"]:
        return "wrong video"
    return (
        "in window"
        if any(start <= prediction["time_s"] <= end for start, end in label["windows"])
        else "outside window"
    )


def summarize(grades):
    positive = grades.count("in window")
    negative = grades.count("correct rejection")
    return dict(timed_hits=positive, correct_rejections=negative, correct=positive + negative)


def compare(name, before, after):
    questions = read(ROOT / f"{name}-queries.json")
    labels = read(ROOT / f"{name}-labels.json")
    rows = []
    for q, y, first, last in zip(questions, labels, before, after, strict=True):
        if q["id"] != y["id"]:
            raise ValueError("Question order differs from labels")
        row = dict(
            id=q["id"],
            text=q["text"],
            expected=y["video"] or "NOT_FOUND",
            inclusive_windows_s=y["windows"],
        )
        for key, answer in (("before", first), ("after", last)):
            row[key + "_grade"] = grade(y, answer)
            row[key] = (
                f"{answer['video_id']} at {answer['time_s']:g} s"
                if answer["status"] == "FOUND"
                else "NOT_FOUND"
            )
        row["visual_check"] = y["check"]
        rows.append(row)
    total = len(rows)
    present = sum(y["video"] is not None for y in labels)
    stats = dict(total=total, present=present, absent=total - present)
    for key in ["before", "after"]:
        stats[key] = summarize([r[key + "_grade"] for r in rows])
    return rows, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT,
        help="Directory with development-after.json and audit-after.json",
    )
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument(
        "--isolate-index",
        type=Path,
        help="Additionally rerun all 55 questions in a separate directory with new IDs and times.",
    )
    args = parser.parse_args()
    all_rows, summaries = [], {}
    for group in ("development", "audit"):
        old = read(ROOT / f"{group}-before.json")
        new = read(args.predictions / f"{group}-after.json")
        part, summaries[group] = compare(group, old, new)
        all_rows.extend({"set": group, **row} for row in part)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    summary = json.dumps(summaries, indent=2)
    (args.out / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    if args.isolate_index:
        from check_stage3 import isolated_search
        from retrieval import Index

        questions, expected = read(Path("queries.json")), read(Path("answers.json"))
        for group in ("audit", "development"):
            questions.extend(read(ROOT / f"{group}-queries.json"))
            expected.extend(read(args.predictions / f"{group}-after.json"))
        isolated_search(Index.load(args.isolate_index), questions, expected, shift=7.25)
