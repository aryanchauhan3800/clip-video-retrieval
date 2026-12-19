"""Interleave search policies with one index and one pair of models."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from main import read_queries, search
from retrieval import Encoder, Index
from verification import ORIGINAL, FAST, PARSED, OBJECTS, SAFE, Verifier
from competition import LabelBank


def benchmark(index, queries, device, repeats=1, objects=False):
    encoder = Encoder(device)
    engine = Verifier(encoder.device, relations=False)
    engine.detector.set_cache_size(0)
    policies = {"always": None, "original": ORIGINAL, "optimized": FAST}
    if objects:
        policies = {"fast": FAST, "parsed": PARSED, "objects": OBJECTS, "safe": SAFE}
        engine.bank = LabelBank(encoder)
    methods = list(policies)
    timings = {name: [] for name in policies}
    answers = {name: [] for name in policies}
    calls = {name: 0 for name in policies}

    def predict(name, query):
        engine.rule = policies[name]
        trace = []
        a, times = search(index, [query], encoder, trace=trace,
                          verifier=engine if engine.rule else None)
        return a[0], times[0], sum(item.get("detector_calls", 0) for item in trace)

    for name in methods:
        for q in queries[:2]:
            predict(name, q)
    for r in range(repeats):
        for i, q in enumerate(queries):
            offset = (r+i) % len(methods)
            for name in methods[offset:]+methods[:offset]:
                answer, ms, count = predict(name, q)
                if r == 0:
                    answers[name].append(answer)
                elif answer != answers[name][i]:
                    raise RuntimeError("A repeated prediction changed")
                timings[name].append(round(ms, 3))
                calls[name] += count
    report = dict(device=encoder.device, detector=engine.detector.device, repeats=repeats,
                  warmup_per_method=min(2, len(queries)), timings={})
    for name, times in timings.items():
        report["timings"][name] = dict(median_ms=round(median(times), 3),
            mean_ms=round(mean(times), 3), p95_ms=sorted(times)[ceil(.95*len(times))-1],
            detector_calls=calls[name], samples_ms=times, answers=answers[name])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=Path("results/stage3/queries.json"))
    parser.add_argument("--out", type=Path, default=Path("results/stage3/study/paired.json"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--objects", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    items = read_queries(args.queries)
    if not items or args.repeats < 1:
        parser.error("At least one repeat and one query required")
    result = benchmark(Index.load(args.index), items, args.device, args.repeats, args.objects)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+"\n")
