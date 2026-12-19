# Stage 3 · When a scene looks right but the object is missing

The original verifier found the gym and the hallway but wrongly returned a dog and a shopping cart. A separate mistake hid a real red hat. We used those three errors to develop a stricter test. It corrected all three, but it also lost two real objects on six new questions.

[Inspect the detector crops](../results/stage3/object-review.jpg) · [First ten](../results/stage3/fresh/comparison.csv) · [Retest](../results/stage3/dev/comparison.csv) · [Frozen six](../results/stage3/audit/comparison.csv)

## What was decided by hand

The code uses pretrained CLIP and Grounding DINO with hand-written parsing, routing, thresholds and a two-frame detector budget. We chose the **0.01 minimum lead** after seeing the cart error and other development scores. This is a tuned setting. Query IDs are carried through for output and logging. Video IDs and timestamps locate and order frames. Neither selects a special answer. Search has no access to the evaluation files in the [isolation test](../check_stage3.py).

The ten extra questions were first tested in the [earlier study](STAGE3.md#ten-new-questions) and scored 7/10. We preserved that result at `a5af30d`. Once we reviewed those errors, the ten became development examples. We saved six more [questions](../evaluation/audit-queries.json) with [visual judgments](../evaluation/audit-labels.json) in `783afb3` and froze the revised runtime at `47f90d6` before one run on the six. We changed no settings in response to those results. All clips had been seen. There is no independent test on new videos.

## Why the three answers changed

**H01 · Red knit hat.** The English tagger marked “hat” as a pronoun and the earlier parser stopped at “knit”. An exploratory probe manually substituted “hat” to test that explanation. In the runtime, [WordNet and the tagger](../grounding.py) recover a dictionary noun after a material, remove a leading material from a compound and prefer a collection's members. For instance, “blue denim jacket” gives “jacket”, while “school bus” and “shopping cart” remain compounds. The recovered hat was visible at V1, 29.5 s. A 9 × 8 pixel proposal there had 76% matching red pixels. Other boxes can also satisfy the color test, so a correct frame does not establish perfect localization.

**H04 · Dog in the gym.** The fast policy checked 35 s but allowed the next candidate, 34 s, through on a strong subject score. Requiring a detector alone still passed a small region with confidence 0.291. Comparing that region with other labels gave “person” a 0.0207 lead over “dog”. Both checked frames failed the comparison. The answer became `NOT_FOUND`.

**H06 · Shopping cart.** The actual [prompt](../evaluation/fresh-queries.json) asks for a person pushing a shopping cart along a locker hallway. The fast shortcut accepted 10 s without verification. The stricter detector proposed a 28 × 24 pixel region below the snack table at 10 s. Its cart similarity was 0.27484 and the best rival, chair, scored 0.26811. The cart led by only 0.00673. At 26 s it trailed by 0.00246. Neither passed. This rejects a weak object match. It does not establish whether anyone was pushing anything.

![Actual detector regions, enlarged crops, scores and decisions for the changed examples and the three new real targets](../results/stage3/object-review.jpg)

The figure uses the actual 512-pixel search inputs. It shows the strongest box for label comparison or the qualifying box with the largest matching color share. For rejected queries it shows the first checked proposal. The optional [gallery overlays](../localize.py) use a separate full-caption pass on larger previews for display only.

## The rule and its limits

- [Search](../verification.py) keeps the existing frame scores and considers five candidates. For an action, an eligible neighbor within one second must reach the clip median if such neighbors exist. A subject gap above 0.06 ends consideration of that frame.
- The first WordNet noun sense of the final word decides whether the subject looks like a place, act, event, phenomenon or state. For those categories, the old uncolored shortcut accepts a gap up to 0.02, or up to 0.04 with a standardized peak of at least 1.75. Physical, unknown and colored subjects require detection. A wrong sense or a missed second object can still produce a bad decision.
- Allocate two detector calls, prioritizing gaps up to 0.04, preserving rank within each group. Return the highest-ranked passing candidate. Require a box at 0.15, raised to 0.60 above a 0.04 gap. Explicit subject colors need 5% matching pixels in the same qualifying box. Color checks can be fooled by lighting or nearby objects.
- For uncolored object proposals below 0.60, [compare](../competition.py) the strongest box using the same frozen CLIP encoder. Use one photo prompt per target and per [standard COCO category](../coco_labels.txt), with names drawn from the [Torchvision category list](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/_meta.py). The 80 labels are independent of the assessment. Exclude the target, first-sense synonyms and broader WordNet terms. Require target cosine minus strongest remaining rival cosine to reach 0.01. The common labels can be incomplete or misleading. The lead measures relative evidence, not probability.

## What the controls showed

| Policy | Supplied correct | Calls / 20 | Median ms | Development correct | Calls / 10 | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| Earlier shortcut | 17/20 | 12 | 44.2 | 7/10 | 10 | 770.9 |
| Revised parser | 17/20 | 12 | 46.3 | 8/10 | 10 | 717.7 |
| Parser and mandatory object boxes | 17/20 | 20 | 581.4 | 8/10 | 13 | 635.6 |
| Add label comparison, current default | 17/20 | 20 | 590.4 | 10/10 | 15 | 999.5 |

[Supplied measurements](../results/stage3/study/objects-paired.csv) · [Development measurements](../results/stage3/dev/paired.csv) · [Detector-only predictions](../results/stage3/dev/objects.json)

We used one Apple M2, MPS for CLIP and CPU for the detector. In each group we warmed each method on two queries, rotated method order and timed two full passes. Times include parsing, encoding, ranking, preview reads and verification. They exclude startup, model and index loading, precomputing the common label bank, file output and review overlays. The CLI builds the bank lazily when first needed. The [supplied samples](../results/stage3/study/objects-paired.json) include stalls of several seconds. The new default averaged 723.9 ms with a 1,370.0 ms 95th percentile. Cost depends on how often a method bypasses detection. Small latency differences are unreliable. A [separate CPU-only repeat](../results/stage3/study/object-cpu.json) after one full pass matched every supplied answer and measured a 585.1 ms median.

The earlier 1,833.8 ms figure was a separate run of the original five-call verifier. The 1,132.6 and 258.9 ms figures came from a [three-pass comparison](STAGE3.md#timing-and-reproduction) of that verifier and the first shortcut. The table above compares the four policies measured together. The latest checks cost more than the shortcut and preserved all supplied outputs. Their benefit appeared on the ten examples used for development.

### Sensitivity and discarded options

| Minimum lead | Supplied | Development | Change from 0.01 |
|---|---:|---:|---|
| 0 or 0.005 | 17/20 | 9/10 | The false cart passes |
| 0.008, 0.009 or 0.010 | 17/20 | 10/10 | Same answers |
| 0.011 or 0.012 | 17/20 | 10/10 | The sign moves from 50 to 49 s |
| 0.015 or 0.020 | 16/20 | 10/10 | Both sign proposals fail |

[Replay](../object_study.py) used the [0.02 trace](../results/stage3/study/object-margin-trace.json), preserving the original detector allocation. A lower lead can only stop the search earlier. The 0.01 replay reproduced every answer and the 35 detector calls across both sets. The [sweep](../results/stage3/study/margins.csv) excludes the frozen six.

Two exploratory checks on known examples also influenced the design. Sending all alternatives to the detector together weakened first-frame target scores for the hydrant and dispensers to 0.081 and 0.086. We kept the detector focused on the requested noun. On the first cart proposal, padding the crop by a quarter of its width and height on each side changed the lead from +0.0067 to +0.0264. Half-size padding gave −0.0044. Remapping the box to the larger preview and varying the text template also changed the lead. These were informal probes. We used the tight crop consistently and made no accuracy claim from those probes.

## Six fresh questions

[Pictures](../results/stage3/audit/overview.jpg) · [First-run trace](../results/stage3/audit/search.json) · [Scoring](../results/stage3/audit/metrics.json)

The first-ranked frame would score 3/6 if always returned. Verification scored **4/6**. It rejected a purple locker, outdoor sofa and open umbrella and found the orange lift at 30 s. It also rejected two real objects. A 17 × 30 pixel ATM proposal favored “refrigerator” by 0.0317. A 33 × 18 pixel backboard crop favored “laptop” by 0.0496. These labels describe competing scores on tiny crops. Neither is a claim about an object actually in the footage. The three positives were static targets with full-clip windows, so this group tests visibility and rejection more than timing.

The new examples show that the rule can reject too aggressively. A next experiment would compare multiple crop scales or a larger preview for small detections, using separately frozen questions on new videos and measuring the added time. We deferred [joint CLIP training with hard negatives](STAGE3.md#proposed-clip-fine-tuning). The [chair-rise experiment](STAGE3.md#chair-rise-experiment) ran separately and contributed no Stage 3 predictions.
