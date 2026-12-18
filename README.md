# Find the moment

Search silent MP4s by text. The index stores frame embeddings and timestamps on disk so a separate search process can return one moment per query without decoding the videos again.

[Stage 1 notes](NOTES.md) · [Contact sheet](contact_sheet.png) · [Answers](answers.json) · [Evaluation](docs/EVALUATION.md) · [Agent log](AGENT_LOG.md) · [Changelog](CHANGELOG.md)

## Stage 1 results

We searched both videos for each of the [five queries](queries.json). The frames below match the [submitted contact sheet](contact_sheet.png).

| Q01 · V1 · 14.5 s | Q04 · V1 · 25.5 s |
|---|---|
| ![Rows of benches in the indoor waiting area](results/stage1/q01-v1.png) | ![A person in a red hat seated on the pink bench near the window](results/stage1/q04-v1.png) |
| Waiting area with rows of benches | Person on the pink bench by the window |

| Q02 · V2 · 17.5 s | Q03 · V2 · 30.5 s | Q05 · V2 · 49 s |
|---|---|---|
| ![A white bus passing through the foreground of the parking lot](results/stage1/q02-v2.png) | ![A cyclist on the left side of the aisle near parked cars](results/stage1/q03-v2.png) | ![A pedestrian crossing the foreground to the left of the red SUV](results/stage1/q05-v2.png) |
| Bus crossing the foreground | Cyclist near parked cars | Pedestrian after the crossings |

[Q05 search analysis](NOTES.md) · [Frame credits](CREDIT.txt)

## Setup and run

Use Python 3.12 from the repository root. Keep MP4s outside the repository. Replace `videos` with their directory path in both commands that read footage. The first run downloads the [pinned CLIP ViT-B/32 weights](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). After caching them, set `HF_HUB_OFFLINE=1` to run offline.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python contact_sheet.py --videos videos
python -m unittest -v
```

Indexing defaults to 2 fps and batches of 16. Both commands prefer CUDA, then Apple MPS, then CPU. Use `--device cpu` to override. The separate contact sheet command reads the returned timestamps and writes `contact_sheet.png`.

## Input and output

[Queries](queries.json) are a JSON array with `id` and `text`. Each output preserves the query ID and order and contains `status`, `video_id` (filename stem), `time_s` (seconds from clip start) and `score`. Stage 1 always returns `FOUND`.

The score ranks candidates. Ordinary search uses cosine similarity. Ordered search uses 75% target similarity and 25% mean reference peak similarity. If no ordered window qualifies, search falls back to the target alone. Scores are uncalibrated. See [scoring details](docs/EVALUATION.md#ranking).

## Reproduce the Stage 1 results

These optional commands overwrite the saved reports. Set `VIDEOS` to the external MP4 directory. The first block rebuilds the normal index, times search after warm-up and produces the two controls and order checks.

```sh
VIDEOS=videos
mkdir -p results
python main.py index --videos "$VIDEOS" --out index 2> results/index.json
python main.py search --index index --queries queries.json --out answers.json --benchmark-runs 10 2> results/search.json
python main.py search --index index --queries queries.json --out results/full-query.json --full-query
python main.py search --index index --queries queries.json --out results/action-only.json --action-only --benchmark-runs 10 2> results/search-action-only.json
python main.py search --index index --queries results/order-queries.json --out results/order-action-only.json --action-only
python main.py search --index index --queries results/order-queries.json --out results/order-check.json 2> results/order-trace.json
python contact_sheet.py --videos "$VIDEOS"
python timeline.py
```

Run the [development comparison](docs/EVALUATION.md) in the same shell with the supplied Stage 1 clips. Only the evaluation script needs the manual labels and replay fixture.

```sh
mkdir -p index/rates
for rate in 1 2 4
do
  python main.py index --videos "$VIDEOS" --fps "$rate" --out "index/rates/$rate" 2> "index/rates/$rate.json"
done
python evaluate.py
```

## Credits

Image and text similarity follows [Radford et al., 2021, Figure 3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf). The contact sheet contains resized frames from AI2SEE's edited MEVA excerpts by Kitware and IARPA under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits and source links](CREDIT.txt).
