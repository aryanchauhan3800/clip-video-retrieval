# Checking interactions with CLIP and nearby frames

[Stage 4 report](STAGE4.md) · [Side-by-side frames](../results/stage4/interaction.jpg) · [All 24 comparisons](../results/stage4/interaction/comparison.csv)

This describes the first interaction experiment at `f94da6b`. The [later tests](GENERALIZATION.md) added activity near the detected surface, single reaches and wearable checks.

## Where contrast helped

[Comparing the full question with its nouns alone](../results/stage4/interaction/ranking-only.json) reduced hits from 12 to 11 on 14 eligible queries. It lost Q10 and left Q06 and Q19 unchanged at the top. We limited this method to explicit placement and exchange phrases. The rules use the wording, never a question number. CLIP stays frozen.

In the ranking-only experiment, we kept the selected clip fixed and compared timestamps without the verifier. Eligibility required an ordinary match with two noun groups. Subtracting the neutral caption alone gave 9/14. Comparing scores to neighboring frames gave 11/14 with the request and 10/14 with boosted scores. These are subset diagnostics and exclude rejections.

For a verified clip, [the new search](../interactions.py) ranks each image view by twice the request similarity minus the similarity to its automatically generated scene description. It checks up to eight candidates at least a second apart and returns `NOT_FOUND` if none passes.

- **Q06, V1.** Both frames show the backpack. The old 14.5 s answer fell half a second outside a local window. We check the object’s alignment with the surface, requested colors and changes in the object region one second either side. Each detailed crop description must score higher than its plain noun. Of the candidates that passed, **52 s** had the strongest combination of cropped appearance, detector confidence and stability. The earlier result was visually plausible.
- **Q19, V4.** CLIP found the snack table at 11 s. Contrast moved the 51.5 s reach from rank 15 to rank 6 before spacing. Only the boosted [shortlist](../results/stage4/interaction/candidate-ranks.json) contained the reach. The check requires people on opposite sides, a hand near both inner edges at tabletop height and a gap that closes then opens. At 50.5, **51.5** and 52.5 s, the gaps between person boxes were 39%, −2% and 30% of person height. Negative means overlap. Our first marker picked a bystander’s hand. We now prefer the hand closest to both people’s shared edge and the surface.

[All other 22 answer records](../results/stage4/interaction/comparison.csv) stayed identical, scores included. Changing every ID, reversing question order and adding 7.25 s to every timestamp preserved all decisions and shifted all returned times accordingly. The isolated process had no videos or review labels. The [saved trace](../results/stage4/search.json) comes from one CLI pass without proposal reuse. Use the separate [benchmark](../results/stage4/measurements.json) for timings.

## What the extra tests caught

Two rewordings and two absent requests gave [three correct decisions out of four](../results/stage4/interaction/probe-before-attribute-check.json) before crop contrast. The detector labeled part of a seated person on a pink bench as a backpack at V1, 56 s. We made the item description compete against the plain noun on the same crop. For that region, “camouflage backpack” scored 0.203 and “backpack” scored 0.223. The specific description lost. The correct Q06 crop at 52 s scored 0.295 for the description and 0.273 for the noun.

| [Extra request](../results/stage4/interaction/probes.json) | First run | [Retest](../results/stage4/interaction/probe-answers.json) |
|---|---|---|
| A · Reworded placement | V1, 46 s | V1, 46 s |
| B · Reworded handoff | V4, 51.5 s | V4, 51.5 s |
| C · Wrong bench color | V1, 56 s | `NOT_FOUND` |
| D · Handoff over a piano | `NOT_FOUND` | `NOT_FOUND` |

These four cases informed development and are excluded from the public counts. The retest does not estimate performance on unseen clips. The extra text comparison uses the same crop embedding. The previous [intermediate build](../results/stage4/interaction/before-attribute-check.json) took 58.64 s for its first pass. The [final run](../results/stage4/measurements.json) took 41.19 s. Both used 65 detector calls. These single runs are sensitive to machine load.

## Repeating the experiment

Use the index and setup in the [README](../README.md#reproduce-stage-4) with the historical commit above. The first command disables only the new interaction checks. The second uses the same saved vectors and previews. The third tests variations of the requests.

```sh
python main.py search --index index --queries queries.json --no-interactions --out index/previous.json
python main.py search --index index --queries queries.json --out index/current.json
python main.py search --index index --queries results/stage4/interaction/probes.json --out index/probes.json
```

**Limits.** Bounding boxes approximate contact. They cannot confirm an item changed hands. In this version, sunglasses contributed to text similarity only. A wrong initial clip, camera movement, crowds or new phrasing can defeat the checks. A specific phrase can score below the plain noun even when the object is present. This conservative test can reject a real match. Q12 at V3, 53.5 s remains a borderline hit.
