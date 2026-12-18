# Find the moment

Search silent MP4s by text. Build the index once and query it in a separate process. The current checkpoint searches four videos for 13 moments.

[Brief notes](NOTES.md) · [Answers](answers.json) · [Contact sheet](contact_sheet.png) · [Before and after](docs/STAGE2.md) · [Agent log](AGENT_LOG.md) · [Changelog](CHANGELOG.md)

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

## Reproduce the comparisons

[Stage 2 experiments](docs/STAGE2.md#reproduction) include all four clips, timing, controls and paired evidence. [Stage 1 notes](docs/STAGE1.md) and the [two-video evaluation](docs/EVALUATION.md) describe the earlier results. For its exact code, outputs and commands, use the [submitted Stage 1 snapshot](https://github.com/aryanchauhan3800/clip-video-retrieval/tree/7749374af4f599ede640e8ca34fb94776ec1c3a9).

## Credits

Image and text similarity follows [Radford et al., 2021, Figure 3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf). Evidence images use resized or cropped frames from AI2SEE's edited MEVA excerpts by Kitware and IARPA under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits and sources](CREDIT.txt).
