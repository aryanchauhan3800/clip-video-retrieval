# Stage 3 · When to return no match

Stage 2 returned a frame for every request. On four videos, our review found **16 requests with visible evidence and four without it**. Stage 3 rejected all four false matches and kept all 16 real requests. The number of answers inside our time windows stayed at 13. Including correct rejections, the result went from **13/20 to 17/20**.

[Before](results/stage3/baseline/answers.json) · [After](answers.json) · [Every judgment](results/stage3/comparison.csv) · [Paired images](README.md#stage-3-results)

**Reading the images.** Teal boxes show estimated subject locations from a separate pass after retrieval. On Q13 the person is visible, but the rise has already ended. The amber Q19 box marks only the snack table. The [location estimates](results/stage3/locations.json) do not affect scores or time windows.

## What changed

A gym scene scored 0.339 for a cyclist, higher than the genuine cyclist at 0.322. A single cutoff that keeps the real rider also keeps the false one. We kept the Stage 2 ranker and checked up to five candidates in order. We return the first passing frame or just the ID and `NOT_FOUND`.

1. Extract a subject from the text. For a generic actor performing an action with a direct object, prefer that object. Compare each candidate with the strongest subject-only CLIP match anywhere in the index.
2. For action queries, check that at least one available neighbor within one second reaches that clip’s median eligible score. A short clip with no neighbor gets no penalty.
3. For a subject without a named color, accept a gap of at most 0.02. Otherwise check a Grounding DINO box. Require a detector score of 0.15, raised to 0.60 when the gap exceeds 0.04. A named color must cover at least 5% of the same qualifying box.

These are shared rules. No question ID, timestamp, expected answer or scene-specific coordinates enter the decision. The [calibration record](evaluation/stage3-protocol.md) explains the numeric choices. [Candidate traces](results/stage3/search.json) show exactly what each check saw.

## What worked and what failed

We saved the [baseline](results/stage3/baseline/) and [review split](evaluation/stage3.json) in `0d5b248`. We chose settings on Q02, Q03, Q05, Q07, Q11, Q14 and Q16, then froze the verifier in `ffc5f78` before measuring the remaining 13. We had seen the videos and baseline answers. This is a small local comparison on familiar footage. The windows are our judgments.

| Method | Calibration correct / 7 | Evaluation correct / 13 | False matches rejected / 4 | Real requests lost / 16 | Correct / 20 |
|---|---:|---:|---:|---:|---:|
| Always return a frame | 5 | 8 | 0 | 0 | 13 |
| One score cutoff | 3 | 2 | 4 | 15 | 5 |
| Standardized peak | 4 | 1 | 3 | 13 | 5 |
| Verify up to five candidates | 7 | 10 | 4 | 0 | **17** |

For the two cutoff controls we maximized balanced accuracy for presence on the seven calibration queries. The resulting thresholds were 0.36432 on peak score and 2.89497 on the peak’s distance above the mean in standard deviations. Both discarded too many genuine requests. The score column above counts correct video and time, plus correct rejections. [Exact metrics](results/stage3/metrics.json)

- **Q14 and Q16, calibration.** The subject check rejected the gym cyclist. The white coach still passed the bus check. Every qualifying box lacked bright yellow pixels, so the color check rejected it. Removing the neighbor test changed no calibration decisions.
- **Q18 and Q20, evaluation.** None of five candidates supported a bright yellow motorcycle helmet in the hallway or a red bicycle at the pink bench. These were the two false matches rejected among 13 evaluation queries. All 11 genuine requests were retained and eight hit their time windows.
- **Q15** moved from V1 at 14.5 s to the third candidate at 50 s. The sign is visible at the left edge in both frames. We count no gain.
- **Q06** shows a plausible backpack at 14.5 s, half a second before the next fixed window. **Q12** is inside its window but the reach is ambiguous. We kept both prior judgments.
- **Q13** still retrieves standing at 44 s instead of [rising at 9.5 s](results/stage2/sampling/q13-frames.jpg). **Q19** retrieves the table at 11 s. The exchange is clearer around 51–51.5 s. The later frames below are for review only.

![Q19 at 11, 51 and 51.5 seconds. The hands meet in the last crop.](results/stage3/q19-review.jpg)

## Limits and cost

The parser can miss secondary attributes. A noun can score well even when the object is absent throughout the archive. Boxes can cover the wrong item. Neighbor scores check persistence, so they cannot prove a change of pose or a handoff. Only five candidates are considered.

The [480-frame index](results/stage3/index.json) at 2 fps stores JPEG previews for local verification. It grew from 2.97 MB to 44.99 MB. Building it took 96.3 s excluding model load. The warm median over one repeat of the same 20 questions rose from [16.7 ms](results/stage3/no-rejection.json) to [1,833.8 ms](results/stage3/search.json), including query processing and verification but excluding model and index loading. CLIP ran on MPS and Grounding DINO on CPU. There were 33 detector calls. Machine load varied and these timings are single runs.

[Setup and reproduction](README.md#setup-and-run) · [Earlier notes](docs/STAGE2_NOTES.md) · [Footage credits](CREDIT.txt)
