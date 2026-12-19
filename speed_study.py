"""Offline replay of frozen predictions. This module is never imported by search."""
import csv
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

from evaluate_stage3 import judge, metrics
from verification import ORIGINAL, Rule, shortlist

ROOT = Path("results/stage3")
STUDY = ROOT/"study"


def read(file):
    return Path(file).read_text(encoding="utf-8")


def data(file):
    return json.loads(read(file))


def write_csv(dest, trials):
    with dest.open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(trials[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(trials)


def aligned(labels, rows):
    if [a["id"] for a in rows] != [y["id"] for y in labels]:
        raise ValueError("Expected identical query IDs and ordering")
    return rows


def replay(records, rule, k=5, prompt=None, probes=None, no_color=False, no_neighbor=False):
    answers, calls = [], 0
    for record in records:
        key = record["id"]
        candidates = record["candidates"][:k]
        colors = () if no_color else record["subject"]["colors"]
        if prompt:
            gaps = probes[key]["gaps"][prompt]
            candidates = [dict(c, gap=gaps[i]) for i, c in enumerate(candidates)]
        if no_neighbor:
            candidates = [dict(c, neighbor_supported=True) for c in candidates]
        i, trace = shortlist(candidates, colors, rule, lambda j: candidates[j]["boxes"])
        calls += sum(c["checked"] for c in trace)
        if i is None:
            answers.append(dict(id=key, status="NOT_FOUND"))
        else:
            c = candidates[i]
            answers.append(dict(id=key, status="FOUND", video_id=c["video"],
                                time_s=c["time"], score=c["score"]))
    return answers, calls


def fresh():
    folder = ROOT/"fresh"
    labels = data("evaluation/fresh-labels.json")
    prompts = aligned(labels, data("evaluation/fresh-queries.json"))
    traces = aligned(labels, data(folder/"search.json")["checks"])
    methods = {mode: aligned(labels, data(folder/(mode+".json")))
               for mode in ("always", "original", "answers")}
    grades = {mode: metrics(labels, out) for mode, out in methods.items()}
    rows = []
    for i, label in enumerate(labels):
        row = dict(id=label["id"], split="new", text=prompts[i]["text"],
                   expected=label["video"] or "absent", check=label["check"])
        for name, out in methods.items():
            a = out[i]
            keys = {"id", "status"}
            if a["status"] == "FOUND":
                keys |= {"video_id", "time_s", "score"}
            assert set(a) == keys and a["status"] in {"NOT_FOUND", "FOUND"}
            field = "stage3" if name == "answers" else name
            row[field] = (f"{a['video_id']} {a['time_s']:g}s" if a["status"] == "FOUND"
                          else a["status"])
            row[field+"_review"] = judge(label, a)
        row.update(subject=traces[i]["subject"]["noun"],
                   reasons=" / ".join(c["reason"] for c in traces[i]["candidates"]))
        rows.append(row)
    write_csv(folder/"comparison.csv", rows)
    (folder/"metrics.json").write_text(json.dumps(grades, indent=2)+"\n")
    return grades


def run():
    setup = data("evaluation/stage3.json")
    labels = data("evaluation/stage2.json")+setup["additional_labels"]
    cal = set(setup["calibration"])
    original = aligned(labels, data(STUDY/"evidence.json")["checks"])
    reduced = aligned(labels, data(STUDY/"full.json")["checks"])
    assert replay(original, ORIGINAL)[0] == data(ROOT/"original/answers.json")
    selected = data(ROOT/"fast/answers.json")
    assert replay(reduced, Rule())[0] == selected
    for a, b in zip(original, reduced, strict=True):
        for c, d in zip(a["candidates"], b["candidates"], strict=True):
            assert all(c[k] == d[k] for k in ("video", "time", "gap", "score", "neighbor_supported"))
    probes = {p["id"]: p for p in data(STUDY/"probe.json")}
    assert set(probes) == cal
    times = {edge: median(t for p in probes.values() for t in p["elapsed_ms"][edge])
             for edge in ("512", "768")}
    trials = []

    def measure(name, rule, subset="all", **options):
        use = [i for i, y in enumerate(labels) if subset=="all" or
               (y["id"] in cal)==(subset=="calibration")]
        records = reduced if rule.preview_edge == 512 else original
        answers, calls = replay([records[i] for i in use], rule, probes=probes, **options)
        changed = [a["id"] for a, i in zip(answers, use, strict=True) if a != selected[i]]
        return dict(test=name, split=subset, **metrics([labels[i] for i in use], answers),
                    calls=calls, changed_from_default=" ".join(changed))

    for subset in ("calibration", "regression", "all"):
        for name, rule, kwargs in [
            ("original", ORIGINAL, {}), ("top one", ORIGINAL, {"k": 1}),
            ("top two", ORIGINAL, {"k": 2}), ("budget two", replace(ORIGINAL, box_budget=2), {}),
            ("gate only", replace(Rule(), box_budget=5, preview_edge=768), {}),
            ("resize only", replace(ORIGINAL, preview_edge=512), {}),
            ("gate and budget", replace(Rule(), preview_edge=768), {}),
            ("one call", replace(Rule(), box_budget=1), {}),
            ("no color", Rule(), {"no_color": True}),
            ("no neighbor", Rule(), {"no_neighbor": True}), ("selected", Rule(), {}),
        ]:
            trials.append(measure(name, rule, subset, **kwargs))
    for prompt in ("a photo of a {}.", "a video of a {}.", "{}"):
        trials.append(measure(prompt, Rule(), "calibration", prompt=prompt))
    write_csv(STUDY/"trials.csv", trials)
    variations = []
    base = Rule()
    for name in ("strong_gap", "max_gap", "box_floor", "strong_box", "color_floor",
                 "min_prominence", "reject_gap"):
        for change in (-20, -10, 10, 20):
            value = round(getattr(base, name)*(1+change/100), 8)
            policy = replace(base, **{name: value})
            variations.append(dict(change_pct=change, value=value, **measure(name, policy)))
    write_csv(STUDY/"sensitivity.csv", variations)
    print("Per-preview medians (ms)", times)
    print("New queries", fresh())


if __name__ == "__main__":
    run()
