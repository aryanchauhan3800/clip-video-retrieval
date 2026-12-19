"""Command line for indexing MP4s and querying the saved frame embeddings."""
import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

from retrieval import MODEL, REVISION, Encoder, Index, build_index, target_clause
from temporal import ordered_best, parse_order
from regions import view_prompts


def read_queries(path):
    queries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list):
        raise ValueError("Expected a JSON list of queries")
    for q in queries:
        if (not isinstance(q, dict) or "id" not in q
                or not isinstance(q.get("text"), str) or not q["text"].strip()):
            raise ValueError("Each query needs an id and nonempty text")
    return queries


def search(index, queries, encoder, mode="temporal", trace=None, verifier=None, exhaustive=False):
    results, latency_ms = [], []
    sync = getattr(encoder, "synchronize", None)
    for q in queries:
        if sync:
            sync()
        start = perf_counter()
        if verifier is not None:
            results.append(verifier.search(index, q, encoder, trace, exhaustive))
            if sync:
                sync()
            latency_ms.append(1000 * (perf_counter() - start))
            continue
        order = parse_order(q["text"]) if mode == "temporal" else None
        if order:
            results.append(ordered_best(index, q["id"], order, encoder, trace))
        else:
            text = target_clause(q["text"]) if mode == "action" else q["text"]
            if index.boxes is not None:
                scene, detail = view_prompts(text)
                results.append(index.best(q["id"], encoder.text(scene), encoder.text(detail)))
            else:
                results.append(index.best(q["id"], encoder.text(text)))
        if sync:
            sync()
        latency_ms.append(1000 * (perf_counter() - start))
    return results, latency_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index")
    build.add_argument("--videos", type=Path, required=True)
    build.add_argument("--fps", type=int, default=2)
    build.add_argument("--batch-size", type=int, default=16)
    build.add_argument("--views", choices=["motion", "grid", "full"], default="motion",
                       help="Two motion crops, six fixed crops or just the full frame")
    find = commands.add_parser("search")
    find.add_argument("--index", type=Path, required=True)
    find.add_argument("--queries", type=Path, required=True)
    modes = find.add_mutually_exclusive_group()
    modes.add_argument("--full-query", dest="mode", action="store_const", const="full",
                       help="Skip order parsing. For raw CLIP scores, index with --views full.")
    modes.add_argument("--action-only", dest="mode", action="store_const", const="action",
                       help="Drop the time condition for supported before/after queries")
    modes.add_argument("--no-rejection", dest="mode", action="store_const", const="temporal",
                       help="Reproduce Stage 2, always returning a frame")
    modes.add_argument("--original-verifier", dest="mode", action="store_const", const="original",
                       help="Run the earlier five-box Stage 3 policy for comparison")
    modes.add_argument("--fast-verifier", dest="mode", action="store_const", const="fast",
                       help="Reproduce the first speed optimization with its original parser")
    modes.add_argument("--object-verifier", dest="mode", action="store_const", const="objects",
                       help="Require object detection without regional label competition")
    modes.add_argument("--stage3", dest="mode", action="store_const", const="stage3",
                       help="Use the previous verification rules without relation checks")
    find.add_argument("--no-interactions", action="store_true",
                      help="Disable contrastive checks for placement and handoffs")
    find.add_argument("--no-detector-cache", action="store_true",
                      help="Run every detector forward pass, including duplicates")
    find.set_defaults(mode="verified")
    find.add_argument("--exhaustive", action="store_true",
                      help="Record box evidence on all five candidates for offline experiments")
    find.add_argument("--benchmark-runs", type=int, default=0,
                      help="Repeat the query list N times after the initial pass for timing")
    for cmd in (build, find):
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.command == "index":
        if min(args.fps, args.batch_size) <= 0:
            parser.error("fps and batch size must be positive")
        start = perf_counter()
        encoder = Encoder(args.device)
        encoder.synchronize()
        loaded = perf_counter()
        index = build_index(args.videos, encoder, args.fps, args.batch_size, views=args.views)
        size = index.save(args.out)
        encoder.synchronize()
        end = perf_counter()
        stats = dict(fps=args.fps, batch_size=args.batch_size, frames=len(index.ids),
                     per_video=dict(Counter(index.ids.tolist())), index_bytes=size,
                     model_load_s=round(loaded - start, 3), index_s=round(end - loaded, 3),
                     total_s=round(end - start, 3))
    else:
        if args.benchmark_runs < 0:
            parser.error("benchmark runs must be nonnegative")
        queries = read_queries(args.queries)
        index = Index.load(args.index)
        encoder = Encoder(args.device)
        trace = []
        verifier = None
        if args.mode in {"verified", "original", "fast", "objects", "stage3"}:
            from verification import FAST, OBJECTS, ORIGINAL, SAFE, Verifier
            if index.previews is None:
                parser.error("Rebuild the index for Stage 3 or use --no-rejection.")
            policies = dict(verified=SAFE, stage3=SAFE, original=ORIGINAL, fast=FAST, objects=OBJECTS)
            verifier = Verifier(encoder.device, policies[args.mode], relations=args.mode == "verified",
                                interactions=not args.no_interactions)
            if args.no_detector_cache or args.mode == "stage3":
                verifier.detector.set_cache_size(0)
        answers, times = search(index, queries, encoder, args.mode, trace, verifier, args.exhaustive)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(answers, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stats = dict(queries=len(queries), mode=args.mode,
                     temporal_checks=[item for item in trace if "events" in item],
                     first_pass_ms=[round(t, 3) for t in times])
        if verifier is not None:
            from grounding import DETECTOR, WEIGHTS
            stats.update(interactions=verifier.interactions and not args.exhaustive,
                         rule=asdict(verifier.rule), detector=DETECTOR, detector_revision=WEIGHTS,
                         detector_device=verifier.detector.device, exhaustive=args.exhaustive,
                         checks=[item for item in trace if "candidates" in item])
        warm = []
        for _ in range(args.benchmark_runs):
            _, times = search(index, queries, encoder, args.mode, verifier=verifier,
                              exhaustive=args.exhaustive)
            warm.extend(times)
        if warm:
            per_query = [round(median(warm[i::len(queries)]), 3) for i in range(len(queries))]
            stats.update(warm_queries=len(warm), median_ms=round(median(warm), 3),
                         mean_ms=round(sum(warm) / len(warm), 3),
                         p95_ms=round(sorted(warm)[len(warm)-1-len(warm)//20], 3),
                         median_ms_in_query_order=per_query)
        if verifier is not None:
            stats["detector_cache"] = verifier.detector._infer.cache_info()._asdict()
    stats["views"] = ("motion" if index.boxes is not None else
                      "grid" if index.tiles is not None else "full")
    stats["tiles_per_frame"] = 0 if index.tiles is None else index.tiles.shape[1]
    stats.update(model=MODEL, revision=REVISION, device=encoder.device)
    print(json.dumps(stats, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
