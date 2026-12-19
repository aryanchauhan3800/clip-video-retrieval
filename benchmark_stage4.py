"""Time a new search process and all individual calls in a fixed query order."""

import subprocess
import sys
from time import perf_counter


def run(launch):
    import argparse
    import csv
    import json
    import math
    import platform
    import statistics
    from pathlib import Path

    from main import read_queries, search
    from retrieval import Encoder, Index
    from verification import Verifier

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries", type=Path, default=Path("queries.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--no-detector-cache", action="store_true")
    p.add_argument("--stage3", action="store_true")
    p.add_argument("--no-interactions", action="store_true")
    args = p.parse_args()
    queries = read_queries(args.queries)
    if not queries:
        p.error("Supply a nonempty query list.")
    index = Index.load(args.index)
    encoder = Encoder(args.device)
    verifier = Verifier(encoder.device, relations=not args.stage3, interactions=not args.no_interactions)
    if args.no_detector_cache or args.stage3:
        verifier.detector.set_cache_size(0)
    encoder.synchronize()
    ready = perf_counter()
    rows, cache, passes, trace = [], [], [], []
    for n in range(4):
        answers = []
        for q in queries:
            encoder.synchronize()
            start = perf_counter()
            answer, _ = search(
                index, [q], encoder, trace=trace if n == 0 else None, verifier=verifier
            )
            encoder.synchronize()
            finish = perf_counter()
            if not rows:
                cold = finish - launch
            rows.append(
                {
                    "phase": "warm" if n else "warmup",
                    "run": n,
                    "id": q["id"],
                    "ms": 1000 * (finish - start),
                }
            )
            answers.extend(answer)
        passes.append(answers)
        if answers != passes[0]:
            raise RuntimeError("Repeated answers changed")
        cache.append(verifier.detector._infer.cache_info()._asdict())
        print(f"Completed pass {n}   {cache[-1]}", flush=True)

    def stats(times):
        return {
            "n": len(times),
            "median_ms": statistics.median(times),
            "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
            "mean_ms": statistics.mean(times),
            "total_s": sum(times) / 1000,
        }

    warm = rows[len(queries) :]
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "device": encoder.device,
        "detector_device": verifier.detector.device,
        "relations": not args.stage3,
        "interactions": verifier.interactions,
        "queries_per_pass": len(queries),
        "warmup_passes": 1,
        "measured_passes": 3,
        "startup_to_ready_s": ready - launch,
        "first_query_s": rows[0]["ms"] / 1000,
        "launch_to_first_answer_s": cold,
        "warmup": stats([r["ms"] for r in rows if not r["run"]]),
        "warm": stats([r["ms"] for r in warm]),
        "warm_by_pass": [stats([r["ms"] for r in warm if r["run"] == n]) for n in range(1, 4)],
        "warm_by_query": {
            q["id"]: stats([r["ms"] for r in warm[i :: len(queries)]])
            for i, q in enumerate(queries)
        },
        "all_passes_identical": True,
        "detector_cache_cumulative": cache,
        "timing": "New process through first answer. GPU synchronized at both timing boundaries. "
        "Full query pass excluded, then 3 passes with per-query feature extraction and "
        "verification. Nearest-rank p95. No file output or review rendering in warm timings.",
        "caching": "Models, index, lexical resources and label embeddings stay in memory. "
        "No answer cache. Detector LRU keys are RGB pixels, dimensions and ordered labels. "
        "maxsize 0 disables reuse. Weights on disk. Filesystem caches were not flushed.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("measurements", info), ("answers", passes[0]), ("trace", trace)):
        (args.out / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (args.out / "timings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(info["warm"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        launch = float(sys.argv[2])
        del sys.argv[1:3]
        run(launch)
    else:
        subprocess.run(
            [sys.executable, __file__, "--worker", str(perf_counter()), *sys.argv[1:]], check=True
        )
