# Stage 4 · New wording and new targets

**The revised search answered 9 of 16 fresh questions correctly.** It found four of ten visible targets in time and rejected five of six absent requests. A query can still fail when a small object is visible or a familiar action is described differently. These are our own questions and review windows on four familiar clips. We have no estimate for unseen videos.

| Set | Earlier Stage 4 | Revised Stage 4 | How to read it |
|---|---:|---:|---|
| [Supplied questions](../queries.json) | 24/24 | 24/24 | Same 24 answer records, including scores and times. Q12 remains borderline. |
| [Development questions](../results/stage4/generalization/development-queries.json) | 7/15 | 15/15 | We inspected these errors and used them to develop the changes. |
| [Fresh questions](../results/stage4/generalization/audit-queries.json) | 7/16 | 9/16 | We froze the search before writing these questions and fixed the labels before running either version. |

[Every extra answer and visual judgment](../results/stage4/generalization/comparison.csv) · [Separate counts](../results/stage4/generalization/metrics.json) · [Detector evidence](../results/stage4/generalization/checks.json)

## How fresh requests compared with Stage 3

The [submitted Stage 3 search](../results/stage4/generalization/stage3-audit-answers.json) scored 5/16 with a median of 0.98 s per question. Frozen Stage 4 scored 9/16 with a median of 3.91 s. We ran Stage 3 later as a separate comparison using commit `010ede8`. Each version processed the same 16 requests once in order on the same M2 and index, after loading. These single passes give a rough cost comparison. The 32.0 ms repeat measurement uses a different workload. [Per-query times and judgments](../results/stage4/generalization/fresh-stage-comparison.csv)

## What changed

We reused the frozen CLIP and Grounding DINO models and the same 2 fps index. These are hand-written English and geometry rules. They never consult the review labels, request IDs, clip names or known answers. No training or fine-tuning took place.

| Problem we saw | What we changed | Development example |
|---|---|---|
| The full image can hide a rider at the edge. | Alternate candidates from full frames and motion crops, then check both positions in the same frame. | The rider appears left of the SUV at 30.5 s and right at 38 s. |
| Searching for clothing alone found the wrong room. A person in the background also moved left. | Search for the actor within the leading scene. Check foot height against the destination and require another step for small movements. | The approach in the gym moved from 53 s to 38 s. |
| A time filter can leave a weak match to empty background. | For ordered queries using the ordinary object verifier, require at least half the peak rise above the clip median inside the allowed interval when that rise reaches 0.02. | Rejected the foreground coach after the bicycle. |
| The first noun check sometimes rejected the entire event. | Treat the clip as a starting point. Combine contrastive ranking with local change around a detected surface. Check proximity, hand position, nearby frames and explicit wearables before returning a match. | The reworded exchange at 51.5 s and the later single reach at 59 s both passed. Hand proximity cannot prove a transfer. |
| A small patch looked like a ball. A pile of packets had a group box. | For weak, unmodified objects, compare the crop against the supporting surface. Allow a bounded group inside the surface for regular plurals. | Rejected a basketball on the table and found the packets at 33 s. |
| The picture search pointed at a small sign. | Require overlapping regions from two medium labels and compare the specific subject against a generic picture in two prompts. | The marker now covers the scales on the left wall. |

## What the fresh check exposed

The two gains were **R02** (the banknote illustration on the wall at V1, 14.5 s) and **R14** (the shared reach over the table at V4, 51.5 s). Both versions rejected the same five absent requests. No previously correct answer became a miss. With 16 examples on familiar footage, a gain of two is preliminary. [Previous evidence](../results/stage4/generalization/previous-checks.json)

- **R01, R09 and R13.** The system retrieved the right scene, then rejected the object. Rack confidence was about 0.18. The stage narrowly beat “bench” by less than the 0.01 margin. The box crops scored below “TV”.
- **R04 and R05.** No candidate verified both the target and landmark in the requested positions. R05 included the correct cycling interval. The trace cannot distinguish a missed landmark from a failed geometry test.
- **R11.** At V3, 52.5 s, a 5 × 5 pixel detection near a person’s head passed as a football on the floor. Compare a larger context crop and test against more empty floors before trusting tiny detections.
- **R16.** The search returned `NOT_FOUND`. The attendant rises at V4, 9.5 s, between sitting at 9 s and standing at 10 s. The shortlist allowed 10 s as an answer but used 9.5 s only for context. [Failure analyses and next tests](STAGE4.md#two-failures-on-fresh-questions)

We kept the search code, thresholds and labels frozen throughout the comparison. A useful next test would freeze a second version and score different camera views, with both real targets and lookalikes. The approach assumes mostly fixed cameras and visible hands or reference objects. It can miss short events, phrases outside the parser and true matches outside its limited shortlist.

## Timing and controls

The [new public benchmark](../results/stage4/generalization/measurements.json) took 8.15 s from launch to the first answer. Its first 24 searches after loading took 38.64 s. Over three repeat passes, the median was 32.0 ms and p95 was 342.4 ms, compared with [32.1 and 81.4 ms previously](../results/stage4/measurements.json). Q19 rose from 71 to 272 ms median on repeats. The new activity scan reads many previews. Q06 still encodes crops. All 186 repeat detector calls reused proposals. A new question can cost much more. The [first pass over 16 fresh requests](../results/stage4/generalization/extra-timings.csv) took 53.07 s with a 3.91 s median. This different mix includes difficult rejections and starts without cached detections. Same Apple M2, MPS encoder and CPU detector, one fresh pass per set.

The [eight earlier probes](../results/stage4/generalization/probe-answers.json) remain separate from all three scores. Changing left to right moved the pedestrian from 49 s to 40.5 s. The wrong bench color, handoff over a piano and reversed walking direction were rejected.

In an [isolated check](../results/stage4/generalization/isolation.txt), all 55 decisions and scores matched after renaming the videos and questions, reversing the input order and adding 7.25 seconds to every indexed timestamp. Each returned time shifted accordingly. The worker received model code, the index and query text with new IDs, without access to the source videos or answer labels. This checks dependence on identifiers and absolute time. It does not rule out overfitting to familiar scenes.

## Reproduce

Use the [setup](../README.md#setup-and-run) and the same saved index. Previous code was `f94da6b`, revised search was `8b3bac4`, and the fresh inputs were saved in `d27f474`. To rerun the previous version, use its checkout and pass absolute paths to this version's query files. The previous answers are included for offline scoring.

```sh
extra=results/stage4/generalization
python main.py search --index index --queries "$extra/audit-queries.json" --out index/audit-after.json
python main.py search --index index --queries "$extra/development-queries.json" --out index/development-after.json
python evaluate_generalization.py --predictions index --out index/review
python benchmark_stage4.py --index index --out index/repeated
diff answers.json index/repeated/answers.json
python evaluate_generalization.py --isolate-index index --out index/isolation-review
```

We gave search only IDs and text. The offline evaluator requires the correct video and a timestamp in a predetermined window, or `NOT_FOUND` for an absent request. The extra sets use inclusive sampled endpoints, following the original 15-question protocol. The supplied questions retain their existing exclusive upper endpoints. These scores do not grade box precision. All 78 unit tests passed, including controls for overlapping picture boxes, small movements, scene selection and inclusive endpoints.
