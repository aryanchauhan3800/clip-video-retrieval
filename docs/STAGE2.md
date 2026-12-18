# Stage 2 experiment

[Brief notes](../NOTES.md) · [Paired frames Q01–05](../results/stage2/original.jpg) · [Q06–09](../results/stage2/objects.jpg) · [Q10–13](../results/stage2/interactions.jpg) · [Per-query results](../results/stage2/comparison.csv)

## Frozen baseline and prediction

Before editing the retrieval code, we ran [the submitted Stage 1 commit](https://github.com/aryanchauhan3800/clip-video-retrieval/commit/7749374af4f599ede640e8ca34fb94776ec1c3a9) on all four videos at 2 fps and all [13 questions](../results/stage2/queries.json). We saved the [predictions and logs](../results/stage2/baseline/) and inspected the original videos. We recorded [review windows](../evaluation/stage2.json) and our prediction in commit `1c1f1cf` before trying the first change.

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

The winning Q11 crop covers the bent torso, hands and floor bag. The bun and shoes are clearer in [nearby frames](../results/stage2/q11-sequence.jpg). Those three enlarged views use the same inspection rectangle for context. The [before/after images](../results/stage2/interactions.jpg) use exactly the rank-one timestamps from the two saved answer files. [Credits](../CREDIT.txt)

## Regressions and ambiguous matches

- **Earlier questions.** Adding the hallway displaced Q01 from V1 to V4 even before the code changed. Fixed crops also sent Q04 to gym seating. The final method recovered both and retained the other three hits. Q03 still places the rider near the edge at 37.5 s. The middle of the crossing is easier to see at 34.5 s. We kept the model's timestamp.
- **Small objects.** Q06 moved from 3.5 to 14.5 s, half a second before the next window. The backpack is visible. We left the miss in the count. For Q07 the hydrant is on the left, while the winning crop covers cars on the right. Correct frame retrieval alone cannot demonstrate object localization.
- **Interactions.** Q10 now shows the red top left of the chairs at 9 s. Q12 at 53.5 s is a borderline hit. The arm is extended, but the gesture is ambiguous. Q13 at 44 s shows someone already standing. The actual rise is around 9–10 s. A follow-up test could compare seated and standing evidence on either side of the candidate frame.

## Cost

The runs used an Apple M2 with 8 GB RAM, MPS and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Each run sampled 480 timestamps at 2 fps. A build covers decoding through writing the index, excluding model loading. Each warm median covers 130 searches after a warm-up pass, including parsing, text encoding, scoring and selection. It excludes loading, JSON I/O and rendering.

| Run | Image vectors | Index bytes | Build | Warm median |
|---|---:|---:|---:|---:|
| Frozen Stage 1 | 480 | 992,476 | [38.868 s](../results/stage2/baseline/index.json) | [20.382 ms](../results/stage2/baseline/search.json) |
| Fixed grid | 3,360 | 6,890,958 | [53.735 s](../results/stage2/grid-index.json) | [12.261 ms](../results/stage2/grid-search.json) |
| Motion | 1,440 | 2,974,400 | [28.282 s](../results/stage2/index.json) | [29.836 ms](../results/stage2/search.json) |
| Full repeat | 480 | 992,476 | [15.703 s](../results/stage2/repeat/full-index.json) | [9.623 ms](../results/stage2/repeat/full-search.json) |
| Motion repeat | 1,440 | 2,974,400 | [31.377 s](../results/stage2/repeat/motion-index.json) | [28.017 ms](../results/stage2/repeat/motion-search.json) |

The original full-frame build was unexpectedly slow. In a consecutive repeat the motion index took about twice as long to build, used three times the storage and needed two text encodings per ordinary query. Both repeats reproduced the corresponding saved arrays, answers and scores. The few timing runs show substantial variation.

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

[Offline tests](../test_regions.py) check whether a changed patch attracts a crop despite a static distractor, local evidence can correct the scene ranking and the result retains the matching frame's timestamp. A separate search in a clean directory with only the four runtime modules, saved index, queries and cached model weights reproduced all 13 answers and scores. Regenerating the contact sheet and all three paired sheets from the source videos produced byte-identical files.
