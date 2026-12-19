# Stage 3 · When to return no match

**On the 20 supplied questions, checking the evidence raised the score from 13/20 to 17/20.** The system rejected all four absent requests and kept all 16 genuine requests. Thirteen of those 16 returned the right moment. The latest object checks preserved every supplied answer but rejected two real objects in a new test.

[All 20 comparisons](results/stage3/comparison.csv) · [Actual verifier crops](results/stage3/object-review.jpg) · [First experiments](docs/STAGE3.md) · [Object experiments](docs/OBJECT_CHECKS.md)

## How the decision works

A gym with no cyclist scored 0.339, higher than an outdoor rider at 0.322. CLIP can recognize the setting while missing the subject. We keep the Stage 2 ranking and check up to five candidates before returning a frame. If none qualify, the output contains just the query ID and `NOT_FOUND`.

1. Use an English tagger and WordNet to extract the subject and its color. Compare the candidate’s subject-only similarity with the best in the index. An action also needs support from a neighboring frame when one is available.
2. Skip candidates more than 0.06 below the subject peak. A place or event can pass on strong CLIP evidence. A physical or unknown subject needs a detector box. Check at most two previews, prioritizing gaps up to 0.04.
3. Require a box score of 0.15, raised to 0.60 for larger gaps. A named color must cover at least 5% of a qualifying box. For weaker uncolored object detections, compare the strongest crop against a fixed set of common objects and require a 0.01 cosine lead.

These are hand-written rules. We chose the lead after reviewing errors on the ten additional questions. Search reads no review labels, answer files or hand-selected times. The [full-size review outlines](results/stage3/locations.json) come from a separate display step. They cannot establish movement.

## What changed

| Question group | Present / absent | Always return a frame | Verified | Absent rejected | Real lost |
|---|---:|---:|---:|---:|---:|
| Original calibration | 5 / 2 | 5/7 | 7/7 | 2/2 | 0/5 |
| Other supplied questions | 11 / 2 | 8/13 | 10/13 | 2/2 | 0/11 |
| [Ten extra questions, first test](results/stage3/fresh/overview.jpg) | 5 / 5 | 5/10 | 7/10 | 3/5 | 1/5 |
| [Same ten, development retest](results/stage3/dev/overview.jpg) | 5 / 5 | 5/10 | 10/10 | 5/5 | 0/5 |
| [Six new questions, frozen test](results/stage3/audit/overview.jpg) | 3 / 3 | 3/6 | 4/6 | 3/3 | 2/3 |

The [original split](evaluation/stage3-protocol.md) used Q02, Q03, Q05, Q07, Q11, Q14 and Q16 for calibration. Q14 and Q16 were absent, as were Q18 and Q20 in the other 13. All four videos were familiar. Results use our visual labels, with one point for the right video and time window or a correct rejection. The six-question baseline uses the saved first-ranked candidate.

The initial parser picked “knit” instead of “hat”. The revised parser found the red hat at V1, 29.5 s. The detector still accepted a dog and a cart in the wrong scenes. Comparing labels on the crops rejected both. In the frozen test this check also rejected the ATM and hoop because the small crops scored higher for a refrigerator and a laptop. One mistake moves the ten-question score by ten percentage points.

## Remaining errors and cost

- **Q06** shows a plausible backpack at 14.5 s, half a second before the next labeled window. **Q12** falls inside its window but the reach is ambiguous. We kept both labels.
- **Q13** returns someone already standing at 44 s. A [separate prototype](docs/STAGE3.md#deferred-work) found the rise at 9.5 s and rejected reversed motion. Its result is excluded.
- **Q19** returns a table at 11 s. By eye, the hands meet around 51.5 s. We used [51, 52) and counted a timing miss. [Three-frame check](results/stage3/q19-review.jpg)

The [2 fps index](results/stage3/index.json) holds 480 frames and occupies 44.99 MB with private previews. On the supplied 20, the new policy used 20 detector calls per pass, up from 12. In a [paired run](results/stage3/study/objects-paired.csv), the warm median rose from **44.2 to 590.4 ms**. A separate CPU-only run measured 585.1 ms. We kept CLIP frozen. [Joint fine-tuning](docs/STAGE3.md#deferred-work) needs additional labeled footage, training and independent evaluation beyond the available time.

[Setup and evaluation](README.md#setup-and-run) · [Thresholds](results/stage3/study/margins.csv) · [Earlier notes](docs/STAGE2_NOTES.md) · [Credits](CREDIT.txt)
