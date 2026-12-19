"""Score saved answers against development windows. Never imported by search."""

import argparse
import csv
import json
from pathlib import Path

from evaluate_stage3 import judge, metrics


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(folder, answers):
    labels = (
        read("evaluation/stage2.json")
        + read("evaluation/stage3.json")["additional_labels"]
        + read("evaluation/stage4.json")
    )
    baseline = read(folder / "baseline/answers.json")
    fields = ["id", "stage3", "stage3_grade", "stage4", "stage4_grade", "changed", "check"]
    rows = []
    for label, old, new in zip(labels, baseline, answers, strict=True):
        row = {"id": label["id"], "check": label["check"]}
        for name, result in (("stage3", old), ("stage4", new)):
            if result["id"] != label["id"]:
                raise ValueError("Use the same queries in the same order")
            keys = {"id", "status"}
            if result["status"] == "FOUND":
                keys.update(("video_id", "time_s", "score"))
                row[name] = f"{result['video_id']} at {result['time_s']:g} s"
            elif result["status"] == "NOT_FOUND":
                row[name] = result["status"]
            else:
                raise ValueError(result)
            if set(result) != keys:
                raise ValueError(result)
            row[name + "_grade"] = judge(label, result)
        row["changed"] = row["stage3"] != row["stage4"]
        rows.append(row)
    with (folder / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        name: metrics(labels, values)
        for name, values in (("stage3", baseline), ("stage4", answers))
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--answers", type=Path, default=Path("answers.json"))
    p.add_argument("--folder", type=Path, default=Path("results/stage4"))
    args = p.parse_args()
    report = json.dumps(compare(args.folder, read(args.answers)), indent=2)
    (args.folder / "metrics.json").write_text(report + "\n")
    print(report)
