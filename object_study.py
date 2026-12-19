"""Score the second review cycle offline. Never import this from search."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from evaluate_stage3 import judge, metrics
from speed_study import ROOT, STUDY, aligned, data, write_csv
from verification import SAFE, decide

DEV = ROOT/"dev"
TRACE = STUDY/"object-margin-trace.json"
STRICT = .02


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2)+"\n")


def collect(index_path):
    # Capture up to the strictest decision. A looser lead can only stop earlier.
    # Keep the six audit queries entirely out of this experiment.
    from main import read_queries, search
    from retrieval import Encoder, Index
    from verification import Verifier
    encoder = Encoder("auto")
    engine = Verifier(encoder.device, replace(SAFE, min_margin=STRICT))
    prompts = read_queries(ROOT/"queries.json") + read_queries(Path("evaluation/fresh-queries.json"))
    trace = []
    search(Index.load(index_path), prompts, encoder, verifier=engine, trace=trace)
    save(TRACE, [r for r in trace if "candidates" in r])


def review(group, prefix):
    root = ROOT/group
    labels = data(f"evaluation/{prefix}-labels.json")
    queries = aligned(labels, data(f"evaluation/{prefix}-queries.json"))
    checks = aligned(labels, data(root/"search.json")["checks"])
    answers = aligned(labels, data(root/"answers.json"))
    # No second inference on the frozen audit. The first ranked candidate is
    # exactly what the prior always-return policy would have selected here.
    before = []
    rows = []
    for q, y, a, record in zip(queries, labels, answers, checks, strict=True):
        c = record["candidates"][0]
        first = dict(id=q["id"], status="FOUND", video_id=c["video"],
                     time_s=c["time"], score=c["score"])
        before.append(first)
        rows.append(dict(id=q["id"], split=group, text=q["text"], expected=y["video"] or "absent",
                         check=y["check"], stage2_video=c["video"], stage2_time=c["time"],
                         stage2_review=judge(y, first), stage3_status=a["status"],
                         stage3_video=a.get("video_id"), stage3_time=a.get("time_s"),
                         stage3_review=judge(y, a), subject=record["subject"]["noun"],
                         reasons=" / ".join(f["reason"] for f in record["candidates"])))
    if group == "dev":
        assert before == data(ROOT/"fresh/always.json")
    save(root/"always.json", before)
    write_csv(root/"comparison.csv", rows)
    scores = {"first_candidate": metrics(labels, before), "verified": metrics(labels, answers)}
    save(root/"metrics.json", scores)
    print(group, scores)


def paired(labels, path, fast, current):
    trials = data(path)
    timers = trials["timings"]
    assert timers["fast"]["answers"] == data(fast)
    assert timers["safe"]["answers"] == data(current)
    rows = []
    for name, t in timers.items():
        answers = aligned(labels, t["answers"])
        assert len(t["samples_ms"]) == trials["repeats"]*len(labels)
        rows.append(dict(policy=name, **metrics(labels, answers),
                         calls_per_pass=t["detector_calls"]/trials["repeats"],
                         median_ms=t["median_ms"], mean_ms=t["mean_ms"], p95_ms=t["p95_ms"]))
    write_csv(path.with_suffix(".csv"), rows)


def replay_lead(checks, lead):
    # Only the final comparison changes. Preserve the original call allocation.
    # A truncated prefix omits later candidates that may have reserved a call.
    if lead > STRICT:
        raise ValueError("The stored trace may end too early for this lead")
    rule = replace(SAFE, min_margin=lead)
    answers, calls = [], 0
    for r in checks:
        answer = dict(id=r["id"], status="NOT_FOUND")
        for c in r["candidates"]:
            reason = c["reason"]
            if c["checked"]:
                calls += 1
                reason = decide(c, r["subject"]["colors"], rule)
            if reason == "pass":
                answer.update(status="FOUND", video_id=c["video"], time_s=c["time"], score=c["score"])
                break
        answers.append(answer)
    return answers, calls


def summarize():
    review("audit", "audit")
    review("dev", "fresh")
    supplied = data("evaluation/stage2.json")+data("evaluation/stage3.json")["additional_labels"]
    extra = data("evaluation/fresh-labels.json")
    checks = aligned(supplied+extra, data(TRACE))
    n = len(supplied)
    ref = data(ROOT/"answers.json")+data(DEV/"answers.json")
    rows = []
    for lead in [0, .005, .008, .009, .01, .011, .012, .015, STRICT]:
        answers, calls = replay_lead(checks, lead)
        if lead == SAFE.min_margin:
            assert answers == ref
            actual = data(ROOT/"search.json")["checks"] + data(DEV/"search.json")["checks"]
            assert calls == sum(r["detector_calls"] for r in actual)
        changed = [a["id"] for a, b in zip(answers, ref, strict=True) if a != b]
        rows.append(dict(min_margin=lead, supplied=metrics(supplied, answers[:n])["correct"],
                         development=metrics(extra, answers[n:])["correct"],
                         calls=calls, changed_predictions=" ".join(changed)))
    write_csv(STUDY/"margins.csv", rows)
    paired(supplied, STUDY/"objects-paired.json", ROOT/"fast/answers.json", ROOT/"answers.json")
    paired(extra, DEV/"paired.json", ROOT/"fresh/answers.json", DEV/"answers.json")
    assert data(DEV/"paired.json")["timings"]["objects"]["answers"] == data(DEV/"objects.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Index for optional development margin trace")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    summarize()
