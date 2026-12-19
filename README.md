# Find the moment

Search silent MP4s by text. Build the index once and query it in a separate process. The current checkpoint searches four videos for 13 moments.

[Stage 2 notes](NOTES.md) · [Answers](answers.json) · [Contact sheet](contact_sheet.png) · [What we tried and learned](docs/STAGE2.md#experiment-results-and-lessons) · [Agent log](AGENT_LOG.md) · [Changelog](CHANGELOG.md)

## Stage 2 results

On the same four videos and 13 questions, Stage 1 matched **8/13** of our fixed development windows. Six fixed crops also matched **8/13**. Two crops around movement with revised prompts and weights matched **11/13**. Counting both disputed cases (Q06 and Q12) or neither gives a [visual range of 10–12/13](docs/STAGE2.md#regressions-and-ambiguous-matches).

Adding six fixed crops to the two motion crops also scored **11/13**. It recovered the backpack (Q06) but lost the waiting room (Q01). We kept the smaller index. [Compare the 16 crop settings](docs/STAGE2.md#does-adding-six-more-crops-help)

We kept [2 fps](docs/STAGE2.md#why-we-kept-2-fps) for half-second coverage of brief actions. The difference from 1 fps was one question. For Q13, 2 fps captured the rise from the chair, but that frame ranked fifth.

**Q11** asks for a person bending over a bag on the floor.

| Stage 1 code on four videos · V1 at 1.5 s | Stage 2 on four videos · V4 at 33.5 s |
|---|---|
| ![Waiting room with bags and dark coats](results/stage2/review/q11-baseline.png) | ![A person bending over a floor bag next to the snack table](results/stage2/review/q11-motion.png) |

[Baseline answers](results/stage2/baseline/answers.json) · [Stage 2 answers](answers.json) · [Paired frames Q01–05](results/stage2/original.jpg) · [Q06–09](results/stage2/objects.jpg) · [Q10–13](results/stage2/interactions.jpg) · [All 13 judgments](docs/STAGE2.md#regressions-and-ambiguous-matches)

## Setup and run

Use Python 3.12 from the repository root. Place all four MP4s together in a directory outside the repository. Set `VIDEOS` to its path. The first run downloads [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). Set `HF_HUB_OFFLINE=1` after caching the weights for offline runs.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
VIDEOS=../videos

python main.py index --videos "$VIDEOS" --out index
python main.py search --index index --queries queries.json --out answers.json
python contact_sheet.py --videos "$VIDEOS"
python -m unittest -v
```

Indexing defaults to 2 fps, batches of 16 images and `--views motion`. Use `--views full` for the Stage 1 baseline or `--views grid` for six fixed crops. Both commands prefer CUDA, then Apple MPS, then CPU. Use `--device cpu` to override. Only indexing and rendering need the original videos.

## Input and output

[Queries](queries.json) are a JSON array of objects with `id` and `text`. Each result preserves its ID and input order and includes `status` (always `FOUND` in Stages 1 and 2), `video_id` (filename stem), `time_s` (seconds from clip start) and `score`. Scores rank frames and have no probability interpretation.

- For ordinary queries, the default score is 25% full-frame cosine similarity plus 75% of the better of two crop similarities at the same time. The grid uses equal weights. Full-frame mode uses one cosine.
- For supported ordering questions, all modes use full-frame vectors. The score combines 75% target similarity with 25% mean reference peak similarity. If no window qualifies, the target alone determines the result. See [how event order works](docs/EVALUATION.md#ranking).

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
