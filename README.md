# Find the moment

Stage 1 retrieves a single frame for each natural-language query across a collection of silent MP4s. For questions involving **before**, **after** or **once**, search estimates event times from the saved CLIP embeddings and ranks candidates in the requested time window.

[Five retrieved frames](contact-sheet.jpg) · [Answers](answers.json) · [Evaluation protocol](evaluation/README.md) · [Agent log](AGENT_LOG.md)

## How the search works

The two one-minute clips contain 3,600 frames. Sampling twice per second leaves 240 images to encode. CLIP ViT-B/32 turns each one into a list of 512 numbers, called an embedding. The index stores that list alongside the video ID and the time the frame appeared.

A search converts the description into another embedding and compares it with the saved frame embeddings. For a question such as “Find the cyclist”, the highest-scoring frame wins. For “Find the cyclist after the bus leaves”, the system first estimates when the bus was present, then ranks the cyclist frames that follow it.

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

## Review of the five supplied queries

| ID | Best frame | Visible evidence |
|---|---|---|
| Q01 | V1 · 14.5 s | Several rows of benches in an indoor waiting area. |
| Q02 | V2 · 17.5 s | A large white bus crossing the near lane. |
| Q03 | V2 · 30.5 s | A cyclist near the left edge between parked vehicles. |
| Q04 | V1 · 25.5 s | A person on the pink bench beside the rear window. |
| Q05 | V2 · 49.0 s | A pedestrian walking left after the foreground crossings. |

## Q05 case study

> Show a pedestrian walking left across the foreground after the bus and bicycle are gone.

### Why the first answer was wrong

[Full-query CLIP](results/full-query.json) ranked the same frame first for Q02 and Q05, a large bus at 17.5 s. The top four Q05 frames all showed the bus. One hypothesis was that naming a visible object gave it a high score even when the sentence asked for its absence.

The [first fix](results/action-only.json) scored only the pedestrian action. That moved Q05 to 49 s and left Q01–Q04 unchanged. But switching “after” to “before” [returned 49 s both times](results/order-action-only.json). Dropping the reference words also dropped the order constraint.

### What the current search does

1. Split the question into the requested action, the time relation and the reference events. Convert “the bus and bicycle are gone” into two separate positive prompts, “bus” and “bicycle”.
2. For each video, compare each prompt with every stored frame. In V2 the strongest bus signal was at 17 s and the strongest bicycle signal at 31 s. Their estimated high-similarity intervals ended at 23 and 35.5 s.
3. Use the later end and a three-second waiting period for departure wording. In this run, the first eligible frame was at 38.5 s. Rank the pedestrian matches inside the eligible part of each qualifying clip. The winner was **V2 at 49 s**. No video name, object name or event time is fixed in the search code.

![Q05 similarity curves. The bus peaks first, followed by the bicycle. The eligible target window begins at 38.5 s and the pedestrian score peaks at 49 s.](results/timeline.png)

### Why keep 49 seconds?

At 40 s, a pedestrian walks left toward the red SUV. The SUV partly hides the walker at 42 s and blocks the view around 43–45 s. At 46 s, a pedestrian emerges on the left side. The timing and path suggest one continuous walk, though the gap makes that uncertain.

Q05 asks for a moment during the walk. It does not require the first appearance. We kept the top-ranked frame at **49 s** because the pedestrian is fully visible in mid-stride. Comparing 48, 49 and 50 s confirms leftward movement. We checked this by eye. The search code does not track people or verify direction.

**What “gone” means here.** The bus and bicycle have cleared the foreground. A bus is visible on the distant road at 49 s. We interpreted Q05 as referring to the earlier foreground crossings.

**Timing limitation.** The cyclist is briefly visible again near 38 s, after the bicycle score has faded. The three-second buffer helps here, but it could exclude an action that follows an exit immediately in another clip.

### Does order actually matter?

On the [reversed question](results/order-queries.json), the new search [picked 12.5 s](results/order-check.json) from the earlier window. Inspection shows **no matching foreground walker** there. Stage 1 always returns the highest-ranked frame, so a different timestamp alone cannot demonstrate a correct answer.

For a stronger check, the evaluation script prepended the last 12 seconds of V2's saved vectors to a temporary copy of the entire sequence. The same walk now appears on both sides of the crossings. This diagnostic changes only the in-memory test sequence.

| Method | “Before” on the replay | “After” on the replay |
|---|---:|---:|
| Action only | 1 s | 1 s |
| Temporal search | 1 s | 61 s |

Both target frames are copies of the same image. Only their placement changes. See the replay entry in the [comparison report](results/comparison.json). The replay is excluded from the accuracy counts.

## Research explored for the search problem

**What the experiments established.** On the 20 development questions at 2 fps, scoring the whole sentence produced 10 hits. Dropping the timing clause gave 12 hits. Estimating event intervals from the same embeddings gave 18 hits. The improvement came from the timing questions. Ordinary scene and action queries stayed at 8 out of 10.

**Which decisions are fixed?** We chose the rules for splitting a question, the score thresholds, the three-second gap and the score weights by hand. The frame scores and the estimated event times come from the current video. The replay tests whether those times change when events move. It cannot establish that the same rules will work on unfamiliar footage.

Two papers suggest ways to learn more of the timing decision from examples. Both were reviewed as alternatives. Neither model was trained, integrated or benchmarked in this checkpoint.

| Research | Relevance to Q05 | What a comparison would require |
|---|---|---|
| [Hendricks et al., Localizing Moments in Video with Temporal Language, EMNLP 2018](https://aclanthology.org/D18-1168/) | MLLC learns which other moments provide useful context for a candidate event. The TEMPO dataset includes questions involving “before” and “after”. | Test whether learned context can distinguish two similar walks on opposite sides of a crossing, including phrasing the current parser misses. |
| [Lei et al., QVHighlights, NeurIPS 2021, §4](https://proceedings.neurips.cc/paper/2021/file/62e0973455fd26eb03e91d5741a4a3bb-Paper.pdf) | Moment-DETR predicts relevant time spans and scores individual clips from video and text features. It could reduce reliance on fixed interval thresholds. | The published model combines CLIP with SlowFast video features and uses text-token features. Our saved frame vectors alone do not match those inputs. A comparison needs compatible weights and features or a retrained model. |

**Why keep the current method?** It runs on the existing index and exposes where each timing estimate came from. A fair follow-up would compare both approaches on new videos with repeated events, brief gaps and missing targets. Measure correctly ordered matches, false matches and latency. A learned model would need to earn its extra cost on those tests.

## Additional questions and sampling rate

We labeled [20 new questions](evaluation/windows.json) before running the comparison. Each hit requires the right video and a time inside a labeled window. Ten questions describe scenes or actions and ten involve timing. For three pairs, both a “before” question and its “after” counterpart must hit to count the pair. These are development results from two familiar videos. The time windows are approximate and several questions share the same event.

| FPS | Frames encoded | Index bytes | Build time | Full sentence | Action only | Temporal | Pairs, temporal |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 120 | 249,436 | 7.162 s | 11/20 | 13/20 | 18/20 | 3/3 |
| **2** | **240** | **497,116** | **8.583 s** | **10/20** | **12/20** | **18/20** | **3/3** |
| 4 | 480 | 992,476 | 11.486 s | 8/20 | 10/20 | 15/20 | 2/3 |

At 2 fps the temporal questions improved from 4/10 with action-only search to 10/10. Scene and action questions stayed at 8/10. S03 selected the parking lot for an indoor ATM. S10 found the bus in full view instead of at the right edge. These misses motivate a later test of local image crops.

**Why 2 fps?** One frame per second cost less and tied on hits, but an event shorter than a second can fall between samples. Two fps halves that gap. Four fps doubles storage again and yielded fewer hits in this run. Small changes in peak location matter near annotation boundaries. For example, the 4 fps S08 result was at 30.27 s, just before the labeled window started at 30.5 s. This comparison does not establish that higher sampling rates generally hurt accuracy.

[Predictions for every run](results/predictions.csv) · [Measurements and reproduction commands](evaluation/README.md)

## Implementation and scores

- **Timestamps.** PyAV decodes each MP4 once per index build. Use frame PTS times its time base, subtracting the stream start in seconds or the first frame timestamp if unavailable. Skip pre-roll and use the first displayed frame at or after each sampling point. Preserve that frame's actual timestamp. Both supplied streams start at zero.
- **Image features.** Fit the entire frame inside 224 × 224 pixels, padding with CLIP's approximate mean color to retain the edges. This preserves the cyclist at the cost of fewer pixels per distant object. Encode in batches of 16. Store normalized 512-dimensional float32 vectors with clip IDs, timestamps, fps, model ID and revision in `frames.npz`.
- **Ordinary queries.** Compute the dot product of a normalized text vector and every image vector. Report the largest cosine similarity, with ties going to the first frame in sorted file and timestamp order.
- **Temporal queries.** [The parser](temporal.py) recognizes simple forms including “A after B” and “Before B, A”. It smooths each reference score curve using a triangular kernel reaching zero at ±1 s. The background is the 20th percentile. Require at least 0.01 cosine rise over background. Take samples above background plus 20% of the rise, bridge gaps up to 3 s and keep the group around the strongest peak.
- **Selection.** For “before”, consider frames strictly earlier than the earliest estimated start. For “after” or “once”, consider frames later than the latest end. Departure phrases add a 3 s buffer. All references must occur in the same video. Rank each video's best eligible frame using 75% target cosine and 25% mean reference peak cosine. The score is a ranking value, with no calibrated probability interpretation.
- **Limits.** If no clip has a usable ordered window, search returns the best target-only frame and marks `fallback` in the diagnostic log. Stage 1 has no rejection threshold and always returns `FOUND`. One dominant interval per reference can miss repeated events. The parser assumes explicit actions and simple clauses. The smoothing, gap and weighting parameters are engineering choices. Their effect on new clips needs further evaluation.

## Runtime

Apple M2, 8 GB RAM, MPS, Python 3.12.14 and cached weights. The [2 fps build](results/index.json) decoded 3,600 frames, encoded 240 and took 12.979 s including model initialization. The table above excludes initialization and includes decoding, sampling, inference and writing the index. Each rate was built once.

The [warm search benchmark](results/search.json) used a separate process, one initial pass and ten timed passes over five queries. Median latency was **8.473 ms** across 50 individual searches, mean 11.826 ms. Q05 took a median of **21.837 ms** because it also encodes the two reference prompts. Timing includes parsing, text encoding, transfer to CPU, scoring and selection. It excludes model and index loading, JSON I/O and review graphics. The first query took 686.497 ms in the initial pass.

## Model and credits

- [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268), revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, loaded through Hugging Face Transformers.
- [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf), especially Figure 3, for normalized image and text similarity.
- The review sheet contains resized frames from AI2SEE's edited MEVA excerpts. Source footage by Kitware and IARPA under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original credits and source links](CREDIT.txt). The search code uses only the supplied video pixels, timestamps, filenames and query text.
