# Find the moment

Search silent MP4s by text. Build the index once and query it in a separate process. Stage 3 checks whether a candidate has enough evidence to return a timestamp. The local comparison covers four videos and 20 questions.

[Stage 3 notes](NOTES.md) · [Answers](answers.json) · [Contact sheet](contact_sheet.png) · [Experiment results](results/stage3/metrics.json) · [Agent log](AGENT_LOG.md) · [Changelog](CHANGELOG.md)

## Stage 3 results

The verifier rejected the four requests we marked absent and retained all 16 present requests. Thirteen returned frames matched our time windows. Including correct rejections, the total rose from **13/20 to 17/20**. Seven questions informed calibration. The remaining 13 improved from 8 to 10 correct. These are local review labels on familiar footage.

The [contact sheet](contact_sheet.png) and the right side of each comparison show estimated locations. Teal outlines mark the subject. Amber marks context only. For Q19 the table is visible while the handoff is missing. The left side keeps the raw frame. [Locations and detection scores](results/stage3/locations.json)

| Before and after | What to inspect |
|---|---|
| [Q01–04](results/stage3/Q01-Q04.jpg) | Waiting room, coach, cyclist and pink bench |
| [Q05–08](results/stage3/Q05-Q08.jpg) | Ordered walk, backpack, hydrant and drink dispensers |
| [Q09–12](results/stage3/Q09-Q12.jpg) | Small items and actions near tables and chairs |
| [Q13–16](results/stage3/Q13-Q16.jpg) | Chair rise, gym cyclist, sign and bus color |
| [Q17–20](results/stage3/Q17-Q20.jpg) | Handbag, helmet, exchange and bicycle |

[Stage 2 on all 20](results/stage3/baseline/answers.json) · [Updated results](answers.json) · [Per-query comparison](results/stage3/comparison.csv) · [Calibration choices](evaluation/stage3-protocol.md) · [Q19 inspection](results/stage3/q19-review.jpg)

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

Use Python 3.12 from the repository root. Place all four MP4s together in a directory outside the repository. Set `VIDEOS` to its path. The first run downloads [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). The first verified search also downloads [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) and the NLTK English perceptron tagger. Cache both models and the tagger before setting `HF_HUB_OFFLINE=1` for offline runs. Rebuild any older index once for the JPEG previews. Keep the index private with the original footage.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
VIDEOS=../videos

python main.py index --videos "$VIDEOS" --out index
python main.py search --index index --queries queries.json --out answers.json
python localize.py --index index
python contact_sheet.py --videos "$VIDEOS" --locations results/stage3/locations.json
python -m unittest -v
```

Indexing defaults to 2 fps, batches of 16 images and `--views motion`. Use `--views full` for the Stage 1 index or `--views grid` for six fixed crops. Pair either with `search --no-rejection` to run the earlier ranker. CLIP prefers CUDA, then Apple MPS, then CPU. The box detector uses CUDA when selected and CPU otherwise to limit memory on Apple Silicon. Use `--device cpu` to override. Only indexing and rendering need the original videos.

### Reproduce Stage 3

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
 For the seven calibration queries, `--exhaustive` records evidence for all five candidates even after one passes. The [saved calibration trace](results/stage3/calibration.json) supplies the removal tests in the evaluation report. Search has no dependency on this file.

## Input and output

[Queries](queries.json) are a JSON array of objects with `id` and `text`. Results preserve the IDs and input order. An absent match returns only `{"id":"demo","status":"NOT_FOUND"}`. Each `FOUND` result also includes `video_id` (filename stem), `time_s` (seconds from clip start) and `score`. Scores rank frames within a query and have no probability interpretation. Verification keeps the original score for the first passing candidate.

- For ordinary queries, the default score is 25% full-frame cosine similarity plus 75% of the better of two crop similarities at the same time. The grid uses equal weights. Full-frame mode uses one cosine.
- For supported ordering questions, all modes use full-frame vectors. The score combines 75% target similarity with 25% mean reference peak similarity. When no interval qualifies, Stage 3 returns `NOT_FOUND`. With `--no-rejection` the target alone determines the result. See [how event order works](docs/EVALUATION.md#ranking).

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
