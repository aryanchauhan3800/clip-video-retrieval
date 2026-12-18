# Manual review protocol

These 20 additional prompts and time windows were written from visual inspection of the two supplied videos before running the prompt set. They are development checks on familiar footage. Several descriptions share the same event. There is no independent test set.

One hit requires the right video and a returned timestamp in any listed half-open interval [start, end) in seconds. The labels approximate visible evidence, exclude clear occlusions and can miss valid alternatives near boundaries. S01–S10 cover scene and action descriptions. T01–T10 include ordering. T01/T02, T03/T04 and T08/T09 request the same target on opposite sides of an event. Count a pair only if both answers hit. References to passing vehicles refer to the foreground lane.

Score full-query CLIP, the earlier approach that drops timing words, and the temporal search on the same inputs. Compare 1, 2 and 4 samples per second. Keep these labels separate from indexing and inference. Inspect Q01–Q05 separately.

## Reproduce the comparison

Run from the project root with the environment described in the [README](../README.md). Set `VIDEOS` to the folder containing the supplied MP4s. The benchmark builds separate indexes for comparison. Normal use needs only one index. The original 2 fps index and the independently rebuilt 2 fps index had identical vectors and timestamps.

```sh
set -e
VIDEOS=videos
mkdir -p index/rates
for rate in 1 2 4
do
  python main.py index --videos "$VIDEOS" --fps "$rate" --out "index/rates/$rate" 2> "index/rates/$rate.json"
done
python evaluate.py
```

The harness removes labels before calling search and writes [180 predictions](../results/predictions.csv) and [run summaries](../results/comparison.json). Full mode uses the entire sentence. Action mode reproduces the earlier before/after split, which did not recognize “once”. Temporal mode uses the current method. The repeated-target replay uses the supplied V2 timeline and assumes its 2 fps index, regular timestamps and the walking event in the final fifth of the clip. Only this diagnostic uses that fixture.

## Reproduce the Stage 1 artifacts

The normal index must already exist. These commands overwrite the report files.

```sh
python main.py search --index index --queries queries.json --out answers.json --benchmark-runs 10 2> results/search.json
python main.py search --index index --queries queries.json --out results/full-query.json --full-query
python main.py search --index index --queries queries.json --out results/action-only.json --action-only
python main.py search --index index --queries results/order-queries.json --out results/order-action-only.json --action-only
python main.py search --index index --queries results/order-queries.json --out results/order-check.json 2> results/order-trace.json
python contact_sheet.py --videos "$VIDEOS"
python timeline.py
```

The [original order check](../results/order-action-only.json) and [current order check](../results/order-check.json) use the same two questions. A correct temporal search may still return an irrelevant frame when the requested target never occurs within the permitted window. The replay in the comparison file creates a positive example for each direction.
