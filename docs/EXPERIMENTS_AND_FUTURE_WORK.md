# Experiments and deferred ideas

This page lists what we tested across the four stages and the ideas we did not implement because of the assessment deadline. All results come from the four supplied clips and our own visual labels. **They are development results. Performance on unseen videos remains unknown.**

## What we tested

CLIP ViT-B/32 stayed frozen throughout. We trained nothing.

| Stage | Experiment | Result | Decision |
|---|---|---|---|
| 1 | Full query vs. action-only query vs. temporal search | 10/20 → 12/20 → 18/20 on development questions | Kept temporal search |
| 1 | Sampling at 1, 2 and 4 fps | 1 fps tied 2 fps. 4 fps lost hits near window edges | Kept 2 fps for half-second resolution |
| 2 | Six fixed crops per frame | 8/13, no gain over the baseline | Dropped |
| 2 | Two motion-based crops plus the full frame | 8/13 → 11/13. Index 3× larger | Kept |
| 2 | Motion crops at 1 fps | 10/13, one query fewer | Kept 2 fps |
| 3 | Reject by score alone (fixed cutoff, or best score vs. query average) | 5/20. Rejected 13–15 of 16 genuine requests | Dropped |
| 3 | Object and colour checks with Grounding DINO | 13/20 → 17/20. All 4 absent requests rejected, no genuine requests lost | Kept |
| 3 | Remove the colour check | 17/20 → 15/20 (white bus accepted as yellow) | Kept the check |
| 3 | Label lead of 0.005 / 0.01 / 0.015 | 0.005 accepted an absent cart. 0.015 missed a real sign | Chose 0.01, a narrow range |
| 3 | Frozen test, six new questions | 4/6. Two real small objects rejected | Documented as a limitation |
| 4 | Position and motion checks across neighbouring frames | 18/24 → 22/24 | Kept |
| 4 | Reverse-order control | Reversed sequences returned `NOT_FOUND` | Kept as a test |
| 4 | Contrastive ranking alone (request vs. scene description without the action) | Lost one hit on 14 eligible queries | Not used alone |
| 4 | Contrastive ranking + interaction checks | 22/24 → 24/24. Other 22 answers unchanged. First pass 30.7 s → 41.2 s | Kept |
| 4 | Four extra probes (rewording, absent cases) | 3/4 at first, 4/4 after an attribute fix | Development only, excluded from counts |
| 4 | Robustness: renamed clips and queries, reversed order, times shifted by 7.25 s | All 55 decisions preserved | Keep the isolation test |
| 4 | Detector cache off vs. on, final search | Repeat median 678.7 → 32.0 ms with identical answers | Reuse proposals within the process |
| 4 | Same 16 fresh requests, Stage 3 vs. final Stage 4 | 5/16 → 9/16 and median 0.98 → 3.91 s | Extra checks cost time on new searches |

The interaction timings above come from an earlier experiment. The [final comparison](STAGE4.md) measures the revised search. On fresh questions it rejected 5/6 absent requests and found 4/10 real targets. [R11 and R16](STAGE4.md#two-failures-on-fresh-questions) show where verification and candidate selection still failed.

Details are in [STAGE1](STAGE1.md), [STAGE2](STAGE2.md), [STAGE3](STAGE3.md), [OBJECT_CHECKS](OBJECT_CHECKS.md), [STAGE4](STAGE4.md) and [INTERACTIONS](INTERACTIONS.md).

## Deferred idea 1: hard-negative training of CLIP

**Not implemented because of the deadline and the small amount of training data.**

### The idea

CLIP trains an image encoder and a text encoder together so that matching pairs land close in a shared space ([CLIP paper, Figure 3](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)).

| Input | Example embedding |
|---|---|
| Text: "car" | [0.80, 0.20, 0.50] |
| Image: car | [0.81, 0.19, 0.51] |
| Image: dog | [0.10, 0.90, 0.20] |

*Illustrative numbers only.*

We do not want every car to produce an identical embedding. Cars differ in colour, shape and background, and identical embeddings would erase those details.

### Why it might help

CLIP's training loss uses the other pairs in a batch as negatives. Most are easy, such as a car against a dog, so nothing forces the model to separate close concepts. Our failures were the hard cases:

| Request | Convincing wrong match | Detail to learn |
|---|---|---|
| Yellow school bus (Q16) | White coach | Colour |
| Person cycling | Person walking | Action |
| Person getting up (Q13) | Person standing | State vs. transition |

Hard-negative training adds such near-misses to each batch, so every image must rank its true caption above them:

```python
# txt_neg: captions with one detail changed, e.g. "a white bus" for a yellow-bus image
logits = logit_scale.exp() * img @ torch.cat([txt, txt_neg]).T   # [N, 2N]
loss = F.cross_entropy(logits, torch.arange(N))
```

Our Stage 3 colour and label checks and the Stage 4 contrastive ranking are inference-time versions of this idea. Training would build the distinction into the embeddings.

### Why we did not train

- **Too little data.** Four short clips and 24 queries cannot train both encoders reliably.
- **Training on the test footage.** Using the assessment clips would invalidate any claim about unseen videos.
- **Risk of forgetting.** A small fine-tune can damage CLIP's general ability.
- **Cost.** Every trained model requires rebuilding the index and re-running the evaluation.

### How we would test it

1. Use a separate, general image–caption dataset and generate hard negatives by swapping one attribute, object or action in each caption.
2. Fine-tune with a low learning rate or LoRA. Compare frozen CLIP, CLIP fine-tuned on ordinary pairs, and CLIP fine-tuned with hard negatives, under the same budget.
3. Rebuild the index and re-run all 24 queries to check for regressions, then test on clips not used anywhere in development.

**Expected limit.** It may reduce colour and object confusions. It will not solve transitions such as getting up, which a single frame often cannot show.

## Deferred idea 2: making the rules generalise

Our checks use hand-written rules and thresholds set on four clips. These changes would make them less tied to that footage. We did not apply them because they would change every score, need a full re-evaluation, and risk regressions close to the deadline.

| Change | Why |
|---|---|
| Relative thresholds (rank or margin within each video) instead of fixed cutoffs | Score ranges differ on new footage |
| Classify requests by type (state, transition, interaction, position, resting on a surface) with the parser, instead of matching words | Catches rewordings such as "passing" or "handing" |
| Combine evidence as a weighted score instead of hard pass/fail gates | One noisy detection would not flip the answer |
| Fall back to the Stage 3 answer when a request type is unrecognised or a check is inconclusive | Safe default |

### Planned checks

- **Paraphrase test:** 3–4 wordings per query should give the same answer.
- **Leave one video out:** set thresholds on three clips, test on the fourth, rotate.
- **Unseen clip:** a short clip with a different resolution, frame rate and camera.
- **Sensitivity:** vary each threshold by ±20% and report which answers flip.

## Other directions

- **Temporal video grounding models** (e.g. Moment-DETR) learn temporal relations end to end. They need pretrained weights and extra video features, and may not transfer to this footage.
- **Vision-language reranking** of the top few candidates would handle any wording but costs more per query.
- **Multi-scale crops** for tiny objects, such as the ATM and hoop rejected in the Stage 3 frozen test.
- **Batched detector calls**, to reduce first-pass latency on queries that have not been cached.
