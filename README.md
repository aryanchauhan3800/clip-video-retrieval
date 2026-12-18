# Find the moment

Stage 1 searches a collection of silent MP4 files for a natural-language description. Each answer identifies one sampled frame by video ID and seconds from the start of that clip.

[View the five frames](contact-sheet.jpg) · [Answers](answers.json) · [Original CLIP results](results/full-query.json) · [Agent log](AGENT_LOG.md)

## Reproduce the run

Use Python 3.12. The first run downloads the pinned CLIP weights from Hugging Face. All video processing runs locally. Keep the videos outside the repository. The examples below assume a local `videos` directory or a symlink to the packet's video folder. An absolute directory path works too.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python contact_sheet.py --videos videos
python -m unittest -v
```

Only indexing and contact sheet generation read video files. Search runs independently with the saved index, the CLIP weights and a JSON list of queries. A file named `lobby.mp4` gets the ID `lobby`. Each query has an `id` and a `text` field. Output preserves input order and IDs. Both commands select CUDA, then Apple MPS, then CPU, in that order. Use `--device cpu` to override. Once the model is cached, set `HF_HUB_OFFLINE=1` to avoid network requests.

## Design

1. **Sample by time.** PyAV decodes each video once in presentation order. The first displayed frame defines zero. For each half-second grid point, take the next available frame and store its actual timestamp. Skip empty intervals after a gap. At 2 fps, a 30 fps clip needs 15 times fewer image encodings. Events shorter than half a second can fall between samples. Set `--fps 4` to halve this gap at roughly twice the encoding cost.
2. **Keep the edges.** Fit each frame into 224 × 224 with its aspect ratio intact, padding with the approximate CLIP mean color. A square center crop can remove a cyclist entering from the left. The trade-off is fewer pixels for small objects.
3. **Index.** Encode batches of 16 images and L2-normalize the 512-dimensional vectors. Save float32 features, video IDs, timestamps, sampling rate, model ID and revision in `frames.npz`. No frames or source paths are stored there.
4. **Rank.** Normalize the text vector and compute its dot product with every frame vector. The maximum is the cosine score in [−1, 1]. It measures relative alignment, with no calibrated probability or rejection threshold. Stage 1 always reports `FOUND`. Ties favor the first frame in sorted filename and timestamp order.

## Review of the five supplied queries

| ID | Best frame | Visible evidence |
|---|---|---|
| Q01 | V1 · 14.5 s | Rows of indoor benches with people waiting. Other times also qualify. |
| Q02 | V2 · 17.5 s | White bus crossing the near lane. |
| Q03 | V2 · 30.5 s | Cyclist near the left edge riding between parked vehicles. |
| Q04 | V1 · 25.5 s | Person seated on the pink bench by the rear window. |
| Q05 | V2 · 49.0 s | Pedestrian moving left in the foreground. See the timing check below. |

### Why the first bus result was wrong for Q05

Full-query CLIP put Q02 and Q05 on the same bus frame at 17.5 s. The four highest Q05 scores were all during the bus crossing. One explanation is that the words describing the earlier objects boosted their visual matches, even though the question asks for a later event.

To test this, hold the image index fixed and score the requested action alone. For simple “A after B” and “A before B” queries the default uses A. It also accepts the form “After B, A”. The raw query remains available with `--full-query`. This moved Q05 from 17.5 s to 49.0 s and left Q01–Q04 unchanged. The first four results matched on inspection in both runs. The fifth now shows the requested foreground action. These five examples informed the change, so they cannot estimate performance on unseen clips.

At 48, 49 and 50 s the pedestrian moves from beside the red SUV toward the left. The earlier foreground bus and cyclist have passed. A bus is visible in the far background at 49 s. This review interprets the query as referring to the earlier foreground crossing. The model itself cannot verify that ordering. A useful counterexample would show the same pedestrian crossing twice, once before and once after the bus. The current rule would give both queries the same ranking.

## Measurements

Recorded on an Apple M2 with 8 GB RAM using MPS, Python 3.12.14 and cached weights. Run these commands to repeat the measurements.

```sh
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json --benchmark-runs 10
python main.py search --index index --queries queries.json --out results/full-query.json --full-query
```

| Quantity | Recorded value |
|---|---:|
| Source frames decoded | 3,600 |
| Frames encoded | 240 (120 per video) |
| Index file | 497,116 bytes |
| Model initialization | 5.255 s |
| Decode, sample, encode and save | 11.097 s |
| Indexing including initialization | 16.351 s |
| Warm latency per query, median | 8.944 ms |
| Warm latency per query, mean | 9.391 ms |

[Timing for indexing](results/index.json) and [timing for search](results/search.json) come from separate processes. Times are rounded independently. After a complete first pass, ten passes over five queries provided 50 single-query measurements. These include text processing, inference, transfer back to CPU, matrix scoring and selection. They exclude loading, JSON I/O and the contact sheet. Text embeddings are recomputed for every call. The first query in the initial pass took 671.779 ms.

## Model and credits

- [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268), revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, loaded through Hugging Face Transformers.
- [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf), especially Figure 3, for normalized image and text similarity.
- The review sheet contains resized frames from AI2SEE's edited MEVA excerpts. Source footage by Kitware and IARPA under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original credits and source links](CREDIT.txt). The search code uses only the supplied video pixels, timestamps, filenames and query text.
