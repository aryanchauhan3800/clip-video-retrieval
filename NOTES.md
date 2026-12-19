# Stage 3 · When to return no match

**On the 20 supplied questions, checking the evidence raised the score from 13/20 to 17/20.** The system rejected all four absent requests and kept all 16 genuine requests. Thirteen of those 16 returned the right moment. The latest object checks preserved every supplied answer but rejected two real objects in a new test.

[All 20 comparisons](results/stage3/comparison.csv) · [Actual verifier crops](results/stage3/object-review.jpg) · [First experiments](docs/STAGE3.md) · [Object experiments](docs/OBJECT_CHECKS.md)

## How the decision works

A gym with no cyclist scored 0.339, higher than an outdoor rider at 0.322. CLIP can recognize the setting while missing the subject. We keep the Stage 2 ranking and check up to five candidates before returning a frame. If none qualify, the output contains just the query ID and `NOT_FOUND`.

1. Use an English tagger and WordNet to extract the subject and its color. Compare the candidate’s subject-only similarity with the best in the index. An action also needs support from a neighboring frame when one is available.
2. Skip candidates more than 0.06 below the subject peak. A place or event can pass on strong CLIP evidence. A physical or unknown subject needs a detector box. Check at most two previews, prioritizing gaps up to 0.04.
3. Require a box score of 0.15, raised to 0.60 for larger gaps. A named color must cover at least 5% of a qualifying box. For weaker uncolored object detections, compare the strongest crop against a fixed set of common objects and require a 0.01 cosine lead.

These are hand-written rules. Search reads no review labels, answer files or hand-selected times. The [full-size review outlines](results/stage3/locations.json) come from a separate display step. They cannot establish movement.

## What we tested with CLIP frozen

| Experiment | Result and lesson |
|---|---|
| [Reject by score alone](results/stage3/metrics.json) | A fixed score cutoff rejected 15 of 16 genuine requests. Comparing the best score with the average for that query still rejected 13. Both methods scored 5/20. |
| [Remove one check at a time](results/stage3/study/trials.csv) | Without color checks the earlier verifier accepted a white bus for Q16 and a nonexistent yellow helmet for Q18. The score fell from 17/20 to 15/20. Removing the neighbor check changed no answers. |
| [Change the number of frames checked](docs/STAGE3.md#where-we-saved-time) | Stopping at the first two ranked frames lost the sign in Q15. Keeping five candidates lets us spend the two detector calls on stronger candidates. |
| [Repair the noun and check the crop](results/stage3/dev/paired.csv) | On ten known queries, better parsing raised the score from 7/10 to 8/10. Requiring a detector box still gave 8/10. Comparing the crop with other labels raised it to 10/10. |
| [Vary the required lead](results/stage3/study/margins.csv) | At 0.005, the system accepted a shopping cart that was absent. At 0.015, it missed a real sign. We chose 0.01 using these examples. |

## Evaluation

| Question group | Present / absent | Always return a frame | Verified | Absent rejected | Real lost |
|---|---:|---:|---:|---:|---:|
| Original calibration | 5 / 2 | 5/7 | 7/7 | 2/2 | 0/5 |
| Other supplied questions | 11 / 2 | 8/13 | 10/13 | 2/2 | 0/11 |
| [Ten extra questions, first test](results/stage3/fresh/overview.jpg) | 5 / 5 | 5/10 | 7/10 | 3/5 | 1/5 |
| [Same ten, development retest](results/stage3/dev/overview.jpg) | 5 / 5 | 5/10 | 10/10 | 5/5 | 0/5 |
| [Six new questions, frozen test](results/stage3/audit/overview.jpg) | 3 / 3 | 3/6 | 4/6 | 3/3 | 2/3 |

The [original split](evaluation/stage3-protocol.md) used Q02, Q03, Q05, Q07, Q11, Q14 and Q16 for calibration. Q14 and Q16 were absent, as were Q18 and Q20 in the other 13. All four videos were familiar. Results use our visual labels, with one point for the right video and time window or a correct rejection. The six-question baseline uses the saved first-ranked candidate.

The initial parser picked “knit” as the object. With the corrected noun, search found the red hat in V1 at 29.5 s. Comparing labels on crops eliminated a false dog in the gym and a false cart in the hallway. The same check missed a real ATM and hoop on the frozen six. Their tiny crops scored higher for “refrigerator” and “laptop”. Each question in the ten-query set is worth ten percentage points.

## Remaining errors and cost

- **Q06** shows a plausible backpack at 14.5 s, half a second before the next labeled window. **Q12** falls inside its window but the reach is ambiguous. We kept both labels.
- **Q13** returns someone already standing at 44 s. A [separate prototype](docs/STAGE3.md#chair-rise-experiment) found the rise at 9.5 s and rejected reversed motion. Its result is excluded.
- **Q19** returns a table at 11 s. By eye, the hands meet around 51.5 s. We used [51, 52) and counted a timing miss. [Three-frame check](results/stage3/q19-review.jpg)

The [2 fps index](results/stage3/index.json) holds 480 frames and occupies 44.99 MB with private previews. On the supplied 20, the new policy used 20 detector calls per pass, up from 12. In a [paired run](results/stage3/study/objects-paired.csv), the warm median rose from **44.2 to 590.4 ms**. A separate CPU-only run measured 585.1 ms.

## Why we deferred training

Q16 showed why a close match can be wrong. A white coach looked like a school bus to the detector. Checking for yellow pixels caught the mistake. We also considered [fine-tuning both CLIP encoders with hard negatives](docs/STAGE3.md#proposed-clip-fine-tuning), such as a white bus paired with a request for a yellow one. The four short videos and 20 supplied queries offered too little variety for a reliable training study. Within the assessment deadline we prioritized testing the frozen model. **We did not train either encoder.**

[Setup and evaluation](README.md#setup-and-run) · [Thresholds](results/stage3/study/margins.csv) · [Earlier notes](docs/STAGE2_NOTES.md) · [Credits](CREDIT.txt)
