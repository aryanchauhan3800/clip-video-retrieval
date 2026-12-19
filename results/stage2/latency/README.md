# Warm search latency

[Raw times in milliseconds](warm-search.csv) · [Experiment](../../../docs/STAGE2.md#cost)

We loaded all three indexes and one CLIP encoder into one Python process on Apple M2 with MPS. We ran the same 13 queries once per index to warm up. We then rotated the order of the three methods across three rounds. Each method occupied each position once. Each round used ten passes in the original query order.

Each row in the CSV holds one pass. The median for each method pools **390 individual queries**, excluding the four metadata columns. It includes parsing, text encoding, scoring and selection. Model and index loading, warm-up, writing answers and rendering images are outside the timer. All measured passes reproduced the warmed answers, which matched the saved predictions for each configuration.

| Method | Round 1 | Round 2 | Round 3 | Pooled median |
|---|---:|---:|---:|---:|
| Full frame at 2 fps | 8.435 | 8.442 | 8.286 | **8.396** |
| Motion crops at 1 fps | 17.057 | 17.119 | 17.241 | **17.122** |
| Motion crops at 2 fps | 17.361 | 17.028 | 17.405 | **17.282** |

## Repeat the measurement

From the repository root, first build the full-frame index and the two [sampling indexes](../../../docs/STAGE2.md#reproduce-the-sampling-comparison). The command writes a new CSV inside the ignored `index/` directory. The recorded run used the same procedure with the original local index paths.

```sh
python - index/recheck/full index/rate-1 index/rate-2 <<'PY'
import csv
import sys
from pathlib import Path
from statistics import median
from main import read_queries, search
from retrieval import Encoder, Index

queries = read_queries(Path("results/stage2/queries.json"))
names = ["full-2fps", "motion-1fps", "motion-2fps"]
indexes = {name: Index.load(Path(path)) for name, path in zip(names, sys.argv[1:], strict=True)}
encoder = Encoder("mps")
reference = {}
for key, index in indexes.items():
    reference[key], _ = search(index, queries, encoder)

samples = {key: [] for key in names}
with open("index/warm-search.csv", "w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["method", "round", "position", "pass", *[q["id"] for q in queries]])
    for r in range(3):
        for pos, key in enumerate(names[r:] + names[:r], start=1):
            for n in range(10):
                result, ms = search(indexes[key], queries, encoder)
                assert result == reference[key]
                times = [round(t, 6) for t in ms]
                samples[key].extend(times)
                writer.writerow([key, r + 1, pos, n + 1, *times])
            print(r + 1, key, round(median(samples[key][-130:]), 3), flush=True)
for key in names:
    print(key, len(samples[key]), round(median(samples[key]), 3))
PY
```
