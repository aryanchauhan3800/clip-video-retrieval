# Stage 2 experiment

[Brief notes](../NOTES.md) · [Paired frames Q01–05](../results/stage2/original.jpg) · [Q06–09](../results/stage2/objects.jpg) · [Q10–13](../results/stage2/interactions.jpg) · [Per-query results](../results/stage2/comparison.csv)

## Frozen baseline and prediction

Before editing the retrieval code, we ran [the submitted Stage 1 commit](https://github.com/aryanchauhan3800/clip-video-retrieval/commit/7749374af4f599ede640e8ca34fb94776ec1c3a9) on all four videos at 2 fps and all [13 questions](../results/stage2/queries.json). We saved the [predictions and logs](../results/stage2/baseline/) and inspected the original videos. We recorded [review windows](../evaluation/stage2.json) and our prediction in commit `1c1f1cf` before trying the first change.

Q11 was one of the eight questions added in Stage 2. The comparison uses the same four clips, 480 samples, CLIP weights and 13 queries on both sides. The [original Stage 1 run](STAGE1.md) only covered five questions on two clips.

**Q11.** The baseline chose V1 at 1.5 s. The waiting room contains dark coats and bags. The requested bend happens in V4, where the person is upright at 25 s, bends over the bag around 27–35 s and stands again by 36 s. Shrinking a 1,920-pixel-wide image to 224 pixels leaves little room for the hands and bag. We predicted that larger local views would move Q11 into V4 during the bend. The risk was losing the surrounding context.

**How we counted.** A hit requires the expected video and a time in an interval including its start and excluding its end. We used one fixed set of windows for every method. Some static objects have a whole-minute window, so even a hit can rely on a scene cue. We also reviewed the top frame from each method. We explored query phrasing, crop placement and weights on these same examples. These are development results.

## What changed

1. **Fixed grid.** Six overlapping views cover the image, with three along the longer dimension. Each spans 40% of that dimension and 64% of the shorter one. We averaged the best crop and full-frame similarity at each timestamp. [This trial](../results/stage2/equal-weight.json) tied the baseline at 8/13. It helped Q10, lost Q04 and left Q11 in V1. Within V4, 33.5 s ranked first. The competing scene still scored higher.
2. **Motion crops.** We suspected that a changing region would isolate the bend more often than a fixed grid. [The proposal code](../regions.py) compares a 96 × 54 RGB thumbnail with the preceding 12 seconds of samples from that clip. It discounts the first 14 intensity levels of mean absolute change and sums the remainder in 11 × 11 neighborhoods. It takes two peaks, suppressing nearby responses after the first. Each square crop spans 45% of the shorter frame dimension. With no change it samples opposite halves. This assumes a mostly stationary camera.
3. **Scoring.** [The index](../retrieval.py) stores the padded scene and both crops as normalized 512-dimensional vectors plus crop coordinates. We remove leading “find” or “show” and an optional “me”, then use “a surveillance image of …” for the scene and “a video of …” for the crops. Search combines 25% full-frame cosine and 75% best crop cosine **at the same timestamp**. [Order queries](EVALUATION.md#ranking) continue to use full frames. Q05 still estimates event intervals from the saved vectors and applies hand-written order rules. Its direction was checked by eye.

## What mattered for Q11?

We kept the same full-frame vectors while varying prompts and region weights. The [control results](../results/stage2/controls.csv) include the winning crop bounds in source pixels, in left, top, right, bottom order.

| Input and scoring | Q01–05 | Q06–13 | Total | Q11 |
|---|---:|---:|---:|---|
| Original text, full frame | 4/5 | 4/8 | 8/13 | V1 · 1.5 s |
| Scene prompt, full frame | 3/5 | 2/8 | 5/13 | V1 · 1.5 s |
| Original text, 75% motion crop | 4/5 | 5/8 | 9/13 | V4 · 33.5 s |
| Two prompts, 50% motion crop | 4/5 | 4/8 | 8/13 | V1 · 3 s |
| Two prompts, 75% motion crop | 5/5 | 6/8 | **11/13** | V4 · 33.5 s |

**More crops alone did not help.** Six fixed crops tied the baseline at 8/13. With two motion crops and the same two [automatically generated prompts](../README.md#how-the-two-prompts-work), increasing the crop weight from 50% to 75% moved Q11 into the hallway. The original wording also found the bend at 75%. The comparison supports using local evidence for Q11. Crop placement, prompt wording and weight all changed between the grid and the final method, so we cannot attribute the entire gain to placement.

**Where motion crops can fail.** Camera movement can dominate both regions. A small object that stays still gives no motion cue once it blends into the background. Q07 illustrates the risk of trusting a correct timestamp as proof of localization.

The winning Q11 crop covers the bent torso, hands and floor bag. The bun and shoes are clearer in [nearby frames](../results/stage2/q11-sequence.jpg). Those three enlarged views use the same inspection rectangle for context. The [before/after images](../results/stage2/interactions.jpg) use exactly the rank-one timestamps from the two saved answer files. [Credits](../CREDIT.txt)

## Regressions and ambiguous matches

The final method recovered Q01 and Q04 and retained the other three earlier hits. Q06 was the only baseline hit that became a miss under our [fixed time windows](../evaluation/stage2.json). We gained Q01, Q10, Q11 and Q12. The two time columns show the actual top results. The window column scores the Stage 2 result. The linked frames are for inspection only. [Image credits](../CREDIT.txt)

| Query | Stage 1 code | Stage 2 | Window | Visual review |
|---|---|---|---|---|
| Q01 | V4 · 1 s | V1 · 39.5 s | Hit | **Clear.** Several rows of benches are visible. Adding V4 had drawn the baseline to a hallway with lockers. |
| Q02 | V2 · 17.5 s | V2 · 20 s | Hit | **Clear.** A large white coach crosses the near lane of the parking lot. |
| [Q03](../results/stage2/review/q03-cycle.jpg) | V2 · 30.5 s | V2 · 37.5 s | Hit | **Later in the same crossing.** Both frames count. Stage 2 caught the cyclist seven seconds later, just before leaving view at the right edge. The position between parked cars is clearer at 34.5 s. |
| [Q04](../results/stage2/review/q04-bench.jpg) | V1 · 25.5 s | V1 · 40.5 s | Hit | **Valid.** One person is seated on the pink bench beside the window. The baseline also shows this person. Fixed crops lost the scene (V3 at 12.5 s). At 59 s a second sitter is closer to the window. The query permits any seated person on that bench. |
| Q05 | V2 · 49 s | V2 · 49 s | Hit | **Depends on the meaning of “gone.”** The pedestrian walks left after the foreground crossings. A bus remains visible on the distant road. A strict requirement that no bus be visible anywhere would exclude this frame. |
| [Q06](../results/stage2/review/q06-backpack.jpg) | V1 · 3.5 s | V1 · 14.5 s | Miss | **Visually correct.** A passerby briefly obscures the backpack. At 14.5 s its camouflage pattern and the black bench are clear again. We resumed counting at 15 s, half a second too late. The baseline at 3.5 s also shows the bag. |
| Q07 | V2 · 30 s | V2 · 42 s | Hit | **Right frame, weak evidence of localization.** The hydrant is visible on the left. The highest-scoring crop covers cars on the right. |
| Q08 | V3 · 55.5 s | V3 · 53.5 s | Hit | **Clear.** Silver dispensers sit on the table beside the bleachers. The query only asks for the objects. Q12 asks for an action at the same table. |
| [Q09](../results/stage2/review/q09-table.png) | V4 · 48 s | V4 · 52 s | Hit | **Valid across many frames.** Orange packets sit at the near end of the table by the lockers. Both 48 s and 52 s work. A whole-minute window cannot tell us whether the packets drove the match. |
| Q10 | V3 · 40.5 s | V3 · 9 s | Hit | **Clear.** The person in red stands on the wooden floor to the left of the leftmost chair. |
| [Q11](../results/stage2/q11-sequence.jpg) | V1 · 1.5 s | V4 · 33.5 s | Hit | **Bend confirmed.** The person bends over the floor bag. Nearby frames make the bun and green shoes easier to verify. |
| [Q12](../results/stage2/review/q12-reach.jpg) | V3 · 54.5 s | V3 · 53.5 s | Hit | **Borderline.** The person in light blue extends an arm beside the drinks. It could be a gesture past the table. The baseline time of 54.5 s falls exactly on the excluded endpoint. A clearer reach toward the items occurs at 43 s. |
| [Q13](../results/stage2/review/q13-rise.jpg) | V4 · 43.5 s | V4 · 44 s | Miss | **Wrong action.** The person in blue is already standing. The sequence shows them seated at 8.5 s, rising at 9.5 s and upright at 10.5 s. |

**Why we report 11/13.** The fixed windows exclude Q06 and include Q12. If we vary only those two judgments, the visual count ranges from **10 to 12 out of 13**. This describes how reviewers might disagree on the same frames. We used the original windows and predictions for every comparison.

| Reading | Q06 · visible backpack | Q12 · ambiguous reach | Total |
|---|---|---|---:|
| Require both the time window and clear visual evidence | Exclude | Exclude | 10/13 |
| **Original time windows** | **Exclude** | **Include** | **11/13** |
| Accept the visible bag and require a clearer reach | Include | Exclude | 11/13 |
| Accept both frames | Include | Include | 12/13 |

## Cost

We used an Apple M2 with 8 GB RAM, MPS and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Build time covers decoding through saving the index and excludes model loading. The tables use the same Stage 2 build and warm search measurement wherever a configuration repeats.

| Method at 2 fps | Frames | Image vectors | Index size | Build | Warm median |
|---|---:|---:|---:|---:|---:|
| Stage 1 code | 480 | 480 | 0.99 MB | [15.7 s](../results/stage2/repeat/full-index.json) | 8.4 ms |
| Stage 2 | 480 | 1,440 | 2.97 MB | [33.7 s](../results/stage2/sampling/2fps-index.json) | 17.3 ms |

**How we timed search.** We loaded one encoder and all three indexes in the same process. After warming each index, we ran three rounds, rotating the method order. Each median pools 390 queries per configuration (13 questions × 10 passes × 3 rounds). The timer includes parsing, text encoding, scoring and selection. It excludes loading, file output and rendering. [Procedure and per-round medians](../results/stage2/latency/README.md) · [Raw measurements](../results/stage2/latency/warm-search.csv)

**Why earlier numbers differ.** Two older 2 fps runs gave [28.0 ms](../results/stage2/repeat/motion-search.json) and [17.3 ms](../results/stage2/sampling/2fps-search.json). Each timed 130 warm queries in a separate process and returned identical answers. We did not measure system load, so we cannot isolate the cause. The common rerun above produced 17.282 ms. The [older build](../results/stage2/repeat/motion-index.json) also took 31.4 s instead of 33.7 s. Build times are individual observations.

<details>
<summary>Original experiment logs</summary>

The first full-frame build took 38.9 s. Its repeat took 15.7 s. We kept the logs to show run-to-run variation. The first grid and motion experiments used different numbers of crops.

| Original run | Build | Warm search |
|---|---|---|
| Full frame | [Index](../results/stage2/baseline/index.json) | [Search](../results/stage2/baseline/search.json) |
| Six fixed crops | [Index](../results/stage2/grid-index.json) | [Search](../results/stage2/grid-search.json) |
| Two motion crops | [Index](../results/stage2/index.json) | [Search](../results/stage2/search.json) |
| Full repeat | [Index](../results/stage2/repeat/full-index.json) | [Search](../results/stage2/repeat/full-search.json) |
| Motion repeat | [Index](../results/stage2/repeat/motion-index.json) | [Search](../results/stage2/repeat/motion-search.json) |
| Motion at 1 fps | [Index](../results/stage2/sampling/1fps-index.json) | [Search](../results/stage2/sampling/1fps-search.json) |

</details>

## Why we kept 2 fps

Could a cheaper index still capture the best frame? We rebuilt the **Stage 2 motion index** once per rate on the same four videos, keeping the 13 queries, review windows, prompts and ranking weights fixed. Both runs used 12 seconds of background history. Changing the rate changes which frames contribute to that history, so crop positions can change even at shared timestamps.

| Sampling | Frames | Index size | Build | Warm median | Q01–05 | Q06–13 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| [1 fps](../results/stage2/sampling/1fps-answers.json) | 240 | 1.49 MB | [18.2 s](../results/stage2/sampling/1fps-index.json) | 17.1 ms | 5/5 | 5/8 | 10/13 |
| [2 fps](../answers.json) | 480 | 2.97 MB | [33.7 s](../results/stage2/sampling/2fps-index.json) | 17.3 ms | 5/5 | 6/8 | **11/13** |

**Why the search times are close.** At 1 fps the index is half the size, but both rates still encode two text prompts for each ordinary query. Only the number of frame comparisons falls. The 0.2 ms difference is small relative to the [variation across rounds](../results/stage2/latency/README.md). The 2 fps answers and scores exactly reproduced the saved Stage 2 file.

**The net difference was one question.** At 1 fps we gained Q06 (the bag is visible at both rates) and lost Q10 and Q11. Q10 moved from 9 s to 52 s, and Q11 switched from the bend at 33.5 s in V4 to the waiting room at 5 s in V1. One question on this development set is too little evidence to claim a general accuracy advantage. We kept **2 fps** for the half-second sampling interval, which can preserve brief transitions. [All 13 results](../results/stage2/sampling/comparison.csv) · [Action frames at both rates](../results/stage2/sampling/actions.jpg)

### Q13 · Sampling and ranking

> Find a person in a blue shirt getting up from the chair behind the snack table.

![V4 at 9, 9.5, 10 and 44 seconds. The person rises in the second frame and is already standing in the last.](../results/stage2/sampling/q13-frames.jpg)

At 1 fps the samples went from 9 s to 10 s, skipping the clearest moment of the rise. At 2 fps the 9.5 s frame scored **0.332967** and ranked **5th of 480** across all four clips. Both rates ranked V4 at **44 s** first (0.341194), when the person was already standing. [Top five at each rate](../results/stage2/sampling/q13-top5.csv) · [Frame credits](../CREDIT.txt)

**Q13 remains a miss at both rates.** At 2 fps the correct frame was available, but the score favored a later pose. **Future work.** We could rerank the top five by looking for a seated pose just before each frame and a standing pose just after it. We have not tested this proposal.

## Reproduction

After [setup](../README.md#setup-and-run), set `VIDEOS` to the combined external video directory. The commands below keep new reports under the ignored `index/` directory. The `full` option reproduced the frozen predictions. For the original executable use the [submitted source](https://github.com/aryanchauhan3800/clip-video-retrieval/tree/7749374af4f599ede640e8ca34fb94776ec1c3a9) with the combined queries and omit `--views`.

```sh
mkdir -p index/recheck
for view in full grid motion
do
  python main.py index --videos "$VIDEOS" --views "$view" --out "index/recheck/$view" 2> "index/recheck/$view-index.json"
  python main.py search --index "index/recheck/$view" --queries queries.json --out "index/recheck/$view-answers.json" --benchmark-runs 10 2> "index/recheck/$view-search.json"
done
python compare_stage2.py --videos "$VIDEOS" --baseline index/recheck/full-answers.json --answers index/recheck/motion-answers.json --out index/recheck
python stage2_controls.py --index index/recheck/motion --out index/recheck/controls.csv
python -m unittest -v test_regions
```

The [offline tests](../test_regions.py) use synthetic inputs. In `test_local_evidence_can_rescue_an_action_from_a_scene_distractor`, the full-frame score favors the lobby. Adding one strong crop must move the result to the hall and return the timestamp of that frame. Separate tests check motion crop placement and timestamp alignment. These checks isolate ranking behavior. The four-video run tests the real CLIP model.

A separate search in a clean directory with only the four runtime modules, saved index, queries and cached model weights reproduced all 13 answers and scores. Regenerating the contact sheet and all three paired sheets from the source videos produced byte-identical files.

### Reproduce the sampling comparison

From the repository root with `VIDEOS` set as above, build a separate index per rate. The CLI logs a single warm run. To reproduce the pooled medians, follow the [three-round timing procedure](../results/stage2/latency/README.md) after building all indexes. The final command inspects Q13 offline using the same two prompts and frame scores as search. It leaves the answers unchanged.

```sh
for fps in 1 2
do
  out="index/rate-${fps}"
  mkdir -p "$out"
  python main.py index --videos "$VIDEOS" --fps "$fps" --views motion --out "$out" 2> "$out/index.json"
  python main.py search --index "$out" --queries queries.json --out "$out/answers.json" --benchmark-runs 10 2> "$out/search.json"
done
python - <<'PY'
from pathlib import Path
import json
import numpy as np
from evaluate import hit
from regions import view_prompts
from retrieval import Encoder, Index

queries = json.loads(Path("queries.json").read_text())
labels = json.loads(Path("evaluation/stage2.json").read_text())
query = next(q["text"] for q in queries if q["id"] == "Q13")
encoder = Encoder("auto")
scene, detail = map(encoder.text, view_prompts(query))
for fps in (1, 2):
    folder = Path(f"index/rate-{fps}")
    answers = json.loads((folder / "answers.json").read_text())
    by_id = {a["id"]: a for a in answers}
    print(fps, "fps, hits", sum(hit(q, by_id[q["id"]]) for q in labels))
    index = Index.load(folder)
    scores = index.scores(scene, detail)
    for rank, i in enumerate(np.argsort(-scores, kind="stable")[:5], 1):
        print(rank, index.ids[i], index.times[i], round(float(scores[i]), 6))
PY
```
