# Find the moment

Search silent MP4s by text. Build the index once, then search from a separate process using only the index and a JSON file of requests.

[Stage 4 report (2-page PDF)](docs/STAGE4.pdf) · [Report and evidence](docs/STAGE4.md) · [New questions](docs/GENERALIZATION.md) · [All 24 answers](answers.json) · [Contact sheet](contact_sheet.png) · [Compared with Stage 3](results/stage4/comparison.csv) · [Setup](#setup-and-run) · [Agent log](AGENT_LOG.md) · [Experiments and future work](docs/EXPERIMENTS_AND_FUTURE_WORK.md) · [Changelog](CHANGELOG.md)

## Stage 4 results

**New searches got slower.** The extra checks raised the median from 0.98 s in Stage 3 to 3.91 s in Stage 4 on the [same 16 fresh questions](results/stage4/generalization/fresh-stage-comparison.csv). Reusing detector proposals helped only on repeated detections. On the 24 public questions, Stage 4’s warm median fell from 678.7 ms to 32.0 ms with caching. All 24 answers and first-pass evidence traces matched. [Controlled comparison](docs/STAGE4.md#measuring-the-detector-bottleneck)

Stage 3 met **18/24** local judgments. Checking positions and motion raised that to **22/24**. Verifying the backpack and exchange brought it to **24/24**. All four absent requests stayed rejected. Q12 remains borderline.

The revised Stage 4 search scored **9/16 on fresh questions**, up from 7/16. It found four of ten visible targets and rejected five of six absent requests. An earlier set of 15 questions went from 7 to 15 after tuning. Both sets use the same four clips. [Review the seven remaining errors](docs/GENERALIZATION.md).

[Backpack and exchange, before and after](results/stage4/interaction.jpg) · [Compare all 24 against the previous Stage 4 run](results/stage4/interaction/comparison.csv)

![Final four requests with markers for the subject and visible context](results/stage4/new-queries.jpg)

[First four improvements](results/stage4/changes.jpg) · [Two posture sequences](results/stage4/transitions.jpg) · [Detector evidence](results/stage4/generalization/public-trace.json) · [Speed measurements](results/stage4/generalization/measurements.json)

## Stage 3 results

[Stage 3 notes](NOTES.md) · [20 questions](results/stage3/queries.json) · [Stage 3 answers](results/stage3/answers.json)

On the supplied questions the verifier rejected all four absent requests and kept all 16 genuine requests. Thirteen matches fell in the right time window, giving **17/20** against **13/20** for always returning a frame. Two absent requests were in the original calibration set and two were outside it.

| Check | Result | How to read it |
|---|---:|---|
| [First ten extra questions](results/stage3/fresh/overview.jpg) | 7/10 | First test of the earlier rule, up from 5/10 for always returning a frame |
| [Development retest](results/stage3/dev/overview.jpg) | 10/10 | We used the three mistakes to improve parsing and catch lookalikes |
| [Six questions after freezing the changes](results/stage3/audit/overview.jpg) | 4/6 | All three absent requests rejected. The ATM and basketball hoop were lost |

The new checks increased the supplied warm median from **44.2 to 590.4 ms** in the same two-pass test. The earlier shortcut is available with `--fast-verifier`. The [initial speed study](docs/STAGE3.md#timing-and-reproduction) used a different run. All the experiments use the same four videos and local visual judgments.

[What the verifier actually saw](results/stage3/object-review.jpg) · [Changes and timings](docs/OBJECT_CHECKS.md) · [What we tested](NOTES.md#what-we-tested-with-clip-frozen) · [First experiments](docs/STAGE3.md) · [Proposed CLIP fine-tuning with hard negatives](docs/STAGE3.md#proposed-clip-fine-tuning)

The [contact sheet](results/stage3/contact_sheet.png) and the right side of each comparison show estimated locations. Teal outlines mark the subject. Amber marks context only. Salmon outlines on the first ten-question review identify false matches after manual inspection. For Q19 the table is visible while the handoff is missing. The left side keeps the raw frame. [Locations and detection scores](results/stage3/locations.json)

| Before and after | What to inspect |
|---|---|
| [Q01–04](results/stage3/Q01-Q04.jpg) | Waiting room, coach, cyclist and pink bench |
| [Q05–08](results/stage3/Q05-Q08.jpg) | Ordered walk, backpack, hydrant and drink dispensers |
| [Q09–12](results/stage3/Q09-Q12.jpg) | Small items and actions near tables and chairs |
| [Q13–16](results/stage3/Q13-Q16.jpg) | Chair rise, gym cyclist, sign and bus color |
| [Q17–20](results/stage3/Q17-Q20.jpg) | Handbag, helmet, exchange and bicycle |

[Stage 2 on all 20](results/stage3/baseline/answers.json) · [Updated results](results/stage3/answers.json) · [Per-query comparison](results/stage3/comparison.csv) · [Calibration choices](evaluation/stage3-protocol.md) · [Q19 inspection](results/stage3/q19-review.jpg)

## Stage 2 results

[Stage 2 notes](docs/STAGE2_NOTES.md) · [Original contact sheet](results/stage2/contact_sheet.png) · [What we tried](docs/STAGE2.md#experiment-results-and-lessons)

On the same four videos and 13 questions, Stage 1 matched **8/13** of our fixed development windows. Six fixed crops also matched **8/13**. Two crops around movement with revised prompts and weights matched **11/13**. Counting both disputed cases (Q06 and Q12) or neither gives a [visual range of 10–12/13](docs/STAGE2.md#regressions-and-ambiguous-matches).

Adding six fixed crops to the two motion crops also scored **11/13**. It recovered the backpack (Q06) but lost the waiting room (Q01). We kept the smaller index. [Compare the 16 crop settings](docs/STAGE2.md#does-adding-six-more-crops-help)

We kept [2 fps](docs/STAGE2.md#why-we-kept-2-fps) for half-second coverage of brief actions. The difference from 1 fps was one question. For Q13, 2 fps captured the rise from the chair, but that frame ranked fifth.

**Q11** asks for a person bending over a bag on the floor.

| Stage 1 code on four videos · V1 at 1.5 s | Stage 2 on four videos · V4 at 33.5 s |
|---|---|
| ![Waiting room with bags and dark coats](results/stage2/review/q11-baseline.png) | ![A person bending over a floor bag next to the snack table](results/stage2/review/q11-motion.png) |

[Baseline answers](results/stage2/baseline/answers.json) · [Stage 2 answers](results/stage2/answers.json) · [Paired frames Q01–05](results/stage2/original.jpg) · [Q06–09](results/stage2/objects.jpg) · [Q10–13](results/stage2/interactions.jpg) · [All 13 judgments](docs/STAGE2.md#regressions-and-ambiguous-matches)

## Setup and run

Use Python 3.12 from the repository root. Place all four MP4s together in a directory outside the repository. Set `VIDEOS` to its path. The first run downloads [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). The first verified search also downloads [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) and the NLTK English perceptron tagger and WordNet. Cache both models and both language resources before setting `HF_HUB_OFFLINE=1` for offline runs. Rebuild any older index once for the JPEG previews. Keep the index private with the original footage.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader averaged_perceptron_tagger_eng wordnet
VIDEOS=../videos

python main.py index --videos "$VIDEOS" --out index
python main.py search --index index --queries queries.json --out answers.json
python -m unittest -v
```

Indexing defaults to 2 fps, batches of 16 images and `--views motion`. Use `--views full` for the Stage 1 index or `--views grid` for six fixed crops. Pair either with `search --no-rejection` to run the earlier ranker. CLIP prefers CUDA, then Apple MPS, then CPU. The box detector uses CUDA when selected and CPU otherwise to limit memory on Apple Silicon. Use `--device cpu` to override. Only indexing and rendering need the original videos. Search reads vectors, video IDs, times and JPEG previews from `frames.npz`. It accepts no source-video path. Weights are pinned in code and listed as model assets in [requirements.txt](requirements.txt). If an asset is unavailable, search stops with a loading error. It never silently disables verification. To prefetch language data, run `python -m nltk.downloader averaged_perceptron_tagger_eng wordnet`.

### Reproduce Stage 4

The search chooses checks from the wording. It tries up to five moments for posture, crossing and ordered motion, eight for left/right positions and twelve for walking without a time condition. Placement, exchanges and single reaches use up to eight moments in the strongest candidate clip. A separate picture check examines up to three clips. The `--no-interactions` option disables the interaction, depiction and interval checks. For an exact historical version, use its commit. Use the same commands with a different path to search any new set of videos or questions. [Run both extra sets](docs/GENERALIZATION.md#reproduce).

Run the following checks separately on the four public clips. The benchmark launches a new worker, excludes a warm-up pass and records three timed passes. The Stage 3 switch replays the previous rules in this checkout. The archived baseline used the actual [submitted commit](results/stage4/baseline/commit.txt).

```sh
python benchmark_stage4.py --index index --stage3 --out index/prior
python benchmark_stage4.py --index index --no-interactions --out index/previous
diff results/stage4/interaction/before/answers.json index/previous/answers.json
python benchmark_stage4.py --index index --no-detector-cache --out index/uncached
python benchmark_stage4.py --index index --out index/repeated
diff results/stage4/baseline/answers.json index/prior/answers.json
diff answers.json index/repeated/answers.json
diff index/uncached/answers.json index/repeated/answers.json
diff index/uncached/trace.json index/repeated/trace.json
python evaluate_stage4.py
python replay_stage4.py --index index
python check_stage3.py --index index --shift 7.25
python contact_sheet.py --videos "$VIDEOS" --locations results/stage4/locations.json
```

The last four commands are offline checks and rendering. The replay uses the saved candidate trace. The isolated test audits archived Stage 3 data, changes all clip and query IDs, reverses query order and shifts all indexed times by 7.25 seconds. Search receives no review files. The supplied location file uses the target box from each new relation check and reuses display markers for identical older answers. Omit `--locations` for plain frames. Rendered frames and review windows never enter retrieval.

[Extra wording probes](results/stage4/probes/queries.json) run with the same search command. The left-side pedestrian stayed at V2, 49 s. The right-side probe moved from [a distant pedestrian at 29 s](results/stage4/probes/right.jpg) to the foreground walker at 40.5 s. The chair rise stayed at V4, 9.5 s and the rightward walk after the crossings was rejected. The [eight diagnostic results](results/stage4/generalization/probe-answers.json) include the four [interaction checks](results/stage4/interaction/probes.json). We exclude these from accuracy counts.

<details>
<summary>Historical Stage 3 reproduction and verification experiments</summary>

### Reproduce Stage 3

Run this historical section in a separate checkout of the [submitted Stage 3 snapshot](https://github.com/aryanchauhan3800/clip-video-retrieval/tree/010ede84ddeb6bb7df95a439c29ebed14e2b4a4c) with its original 20 queries and the setup above.

The [submitted Stage 2 code](https://github.com/aryanchauhan3800/clip-video-retrieval/tree/74a2f1eb7625030838c5a1368b51ba75d593574a) generated the frozen predictions. The following commands compare them with a fresh run after the models are cached. They write the updated answers and review artifacts in this checkout. Only the offline evaluation and presentation scripts read review files.

```sh
export HF_HUB_OFFLINE=1
python main.py search --no-rejection --index index --queries queries.json --out index/before.json
diff results/stage3/baseline/answers.json index/before.json
python main.py search --index index --queries queries.json --out answers.json --benchmark-runs 1 2> results/stage3/search.json
python evaluate_stage3.py
python localize.py --index index
python contact_sheet.py --videos "$VIDEOS" --locations results/stage3/locations.json
python compare_stage3.py --videos "$VIDEOS" --locations results/stage3/locations.json --gallery index/review.html
```

The optional HTML gallery embeds frames for offline zoom. **Hide boxes** reveals the original image, and a second click on the enlarged image zooms toward its marker. Keep the gallery local.

### How the boxes are generated

After search, [localize.py](localize.py) runs Grounding DINO again on the exact saved preview using the target clause. It scores detections on the subject words within the full caption. This can distinguish a camouflage backpack from other bags or favor a person whose box contains the requested shirt. A grouped request can show several separate boxes. When a subject has no proposal above the display threshold, a visible nearby object may be marked as context only. Rejected requests receive no box. Locations are estimates and can be wrong. They do not establish motion or identify the pixels that caused the ranking.

This optional step uses the cached index and keeps the search JSON schema, scores, latency measurement and timestamps unchanged. Omit the localization command and both `--locations` flags to render plain frames.

### How verification reads a query

The [English parser](grounding.py) removes a leading request such as “find” and uses part-of-speech tags to read the first noun group. For a generic actor followed by an action and a determiner, it prefers the direct object. For example, “a person carrying a red suitcase” gives `suitcase` and `red`. A color on a later garment or background object can be missed. WordNet helps distinguish a material from its following noun and a collection from its members. The parser now reads “red knit hat” as `hat` with color `red` and keeps “shopping cart” together. The first dictionary sense can be wrong. Multiple clauses, unusual verbs and implied objects remain difficult.

The default [verifier](verification.py) requires a detection for a concrete or unknown subject. It uses shared thresholds and a fixed [COCO vocabulary](coco_labels.txt) to [compare weak uncolored detections](competition.py). The 0.01 minimum lead was chosen by hand after reviewing development errors. No per-question prompts, IDs, labels or target times enter the decision. See [the decision rules and limitations](docs/OBJECT_CHECKS.md).

Named colors come from Pillow’s color vocabulary. For a named subject color we count matching HSV pixels inside a qualifying detector box. The hue tolerance is 22 degrees. “Bright” raises the minimum saturation and brightness. Grays use low saturation and a brightness tolerance. Alternatives such as “pink or red” can share the same test. Lighting, tiny objects, several nouns and colors that belong to a different item can all cause errors.

### Replay the evaluation

With the saved outputs, these commands use no model downloads. The second review scores the two extra sets separately and recomputes paired results and margin sensitivity. The first review stays in `results/stage3/fast` and `results/stage3/fresh`.

```sh
python evaluate_stage3.py
python speed_study.py
python object_study.py
python check_stage3.py
```

To inspect the second review from the saved decisions, run the following. Only the rendering commands need the source videos. The crop review uses the private index.

```sh
R=results/stage3
python review_objects.py --index index
python compare_stage3.py --dev --videos "$VIDEOS" --locations "$R/dev/locations.json" --gallery index/retest.html
python compare_stage3.py --audit --videos "$VIDEOS" --locations "$R/audit/locations.json" --gallery index/six.html
python compare_stage3.py --fresh --videos "$VIDEOS" --locations "$R/fresh/locations.json" --gallery index/first-ten.html
```

To repeat the development experiments and measure timings, use a disposable checkout with a rebuilt index. These commands replace experiment files. The historical 7/10 and the six-question audit remain separate. The audit was run once using the default search with `--queries evaluation/audit-queries.json`, saving its output and stderr in `results/stage3/audit`.

```sh
export HF_HUB_OFFLINE=1
R=results/stage3
S="$R/study"
python main.py search --index index --queries evaluation/fresh-queries.json --out "$R/dev/answers.json" 2> "$R/dev/search.json"
python main.py search --object-verifier --index index --queries evaluation/fresh-queries.json --out "$R/dev/objects.json" 2> "$R/dev/object-trace.json"
python main.py search --index index --device cpu --queries queries.json --out "$S/object-cpu-answers.json" --benchmark-runs 1 2> "$S/object-cpu.json"
python benchmark_stage3.py --index index --objects --repeats 2 --out "$S/objects-paired.json"
python benchmark_stage3.py --index index --objects --repeats 2 --queries evaluation/fresh-queries.json --out "$R/dev/paired.json"
python object_study.py --collect index
python check_stage3.py --index index
```

The isolated test creates new query and video IDs, reverses the question order and runs a separate process with only runtime modules, the fixed vocabulary, cached models, language data, renamed index and questions. Exact numerical comparisons use the same device and weights.

<details>
<summary>Reproduce the first speed study and the earlier verifier</summary>

The original verifier used five 768-pixel previews. For the faster policy use `--fast-verifier`. The exhaustive flag saves extra boxes for offline replay and preserves the ordinary decision budget. The first study reconstructed prominence from saved vectors and checked the scores. Use commit `a5af30d` for the exact historical files.

```sh
S=results/stage3/study
python main.py search --original-verifier --exhaustive --index index --queries queries.json --out index/old.json 2> "$S/evidence.json"
python main.py search --fast-verifier --exhaustive --index index --queries queries.json --out index/full.json 2> "$S/full.json"
diff results/stage3/fast/answers.json index/full.json
python calibration_probe.py --index index
python benchmark_stage3.py --index index --repeats 3
python main.py search --fast-verifier --index index --queries evaluation/fresh-queries.json --out index/ten.json
diff results/stage3/fresh/answers.json index/ten.json
python speed_study.py
```

</details>

</details>

## Input and output

[Queries](queries.json) are a JSON array of objects with `id` and `text`. Results preserve the IDs and input order. An absent match returns only `{"id":"demo","status":"NOT_FOUND"}`. Each `FOUND` result also includes `video_id` (filename stem), `time_s` (seconds from clip start) and `score`. Scores rank frames within a query and have no probability interpretation. The ordinary verifier returns the similarity of the first passing candidate.

- For ordinary queries, the default score is 25% full-frame cosine similarity plus 75% of the better of two crop similarities at the same time. The grid uses equal weights. Full-frame mode uses one cosine.
- For supported ordering questions, the earlier search used full-frame vectors. The score combines 75% target similarity with 25% mean reference peak similarity. When no interval qualifies, Stage 3 returns `NOT_FOUND`. With `--no-rejection` the target alone determines the result. See [how event order works](docs/EVALUATION.md#ranking).

- Stage 4 ranks left/right positions with full frames and uses the ordinary regional score for chair transitions. A bend followed by standing averages the full-query and regional scores, checking order locally within the video. Moving crossings average regional and ordered scores when a time condition is present. The ordered score restricts eligible times. Directional walks use the ordered score when available. See [relations.py](relations.py). The optional `--exhaustive` switch is a Stage 3 diagnostic and bypasses these new checks.

- [Interaction checks](interactions.py) return the selected frame’s contrast score. For each view, add the margin over an automatically generated scene description to the full request similarity. If there is no scene description, keep the full request similarity. For placement, a modified noun must beat the noun alone on that crop. We choose among qualifying frames by object appearance, detection strength and stability. That separate quality score is in the diagnostic trace. See [the four extra tests](docs/INTERACTIONS.md#what-the-extra-tests-caught). Exchanges take the first passing frame.

## How the two prompts work

For every ordinary query in motion mode, [`view_prompts`](regions.py) removes a leading “find” or “show”, an optional “me” after it and trailing periods. It inserts the remaining text into two fixed templates. The function takes only the query text. It receives no query ID, clip ID, timestamp or evaluation label.

| View | Template | Example for “Find a red umbrella.” |
|---|---|---|
| Full frame | `a surveillance image of {text}.` | a surveillance image of a red umbrella. |
| Both crops | `a video of {text}.` | a video of a red umbrella. |

**Limits.** This approach assumes a mostly stationary camera. Camera motion can draw both crops away from the action. A stationary object can blend into the background and give no motion cue. The full frame still contributes to the score, but a correct frame alone cannot prove the model located the object.

## Reproduce the comparisons

[Stage 2 experiments](docs/STAGE2.md#reproduction) include all four clips, timing, controls and paired evidence. [Stage 1 notes](docs/STAGE1.md) and the [two-video evaluation](docs/EVALUATION.md) describe the earlier results. For its exact code, outputs and commands, use the [submitted Stage 1 snapshot](https://github.com/aryanchauhan3800/clip-video-retrieval/tree/7749374af4f599ede640e8ca34fb94776ec1c3a9).

## Stage 1 results

We searched both videos for each of the [five queries](evaluation/stage1-queries.json). The frames below match the [submitted contact sheet](https://github.com/aryanchauhan3800/clip-video-retrieval/blob/7749374af4f599ede640e8ca34fb94776ec1c3a9/contact_sheet.png).

| Q01 · V1 · 14.5 s | Q04 · V1 · 25.5 s |
|---|---|
| ![Rows of benches in the indoor waiting area](results/stage1/q01-v1.png) | ![A person in a red hat seated on the pink bench near the window](results/stage1/q04-v1.png) |
| Waiting area with rows of benches | Person on the pink bench by the window |

| Q02 · V2 · 17.5 s | Q03 · V2 · 30.5 s | Q05 · V2 · 49 s |
|---|---|---|
| ![A white bus passing through the foreground of the parking lot](results/stage1/q02-v2.png) | ![A cyclist on the left side of the aisle near parked cars](results/stage1/q03-v2.png) | ![A pedestrian crossing the foreground to the left of the red SUV](results/stage1/q05-v2.png) |
| Bus crossing the foreground | Cyclist near parked cars | Pedestrian after the crossings |

[Q05 search analysis](docs/STAGE1.md) · [Frame credits](CREDIT.txt)

## Credits

Image and text similarity follows [Radford et al., 2021, Figure 3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf). Evidence images use resized or cropped frames from AI2SEE's edited MEVA excerpts by Kitware and IARPA under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits and sources](CREDIT.txt).
