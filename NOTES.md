# Stage 3 · When to return no match

**The verifier raised the score from 13/20 to 17/20 on the supplied questions.** It rejected the four requests we judged absent and kept all 16 genuine requests. Thirteen returned frames matched the right video and time. On ten new questions the score rose from 5/10 to 7/10. Both versions of the verifier made the same three errors on that set.

[Before](results/stage3/baseline/answers.json) · [After](answers.json) · [All 20 judgments](results/stage3/comparison.csv) · [New questions in pictures](results/stage3/fresh/overview.jpg) · [Experiments](docs/STAGE3.md)

## The decision

An indoor scene with no cyclist scored 0.339, above an actual outdoor rider at 0.322. A high CLIP score can reflect the setting alone. Search now considers five ranked frames and returns the first that passes. If none pass, the answer contains only the query ID and `NOT_FOUND`.

1. Extract the main subject and any color attached to it. Compare each frame’s subject-only CLIP score with the best such score anywhere in the archive. For actions, require support from a nearby eligible frame in the same video if one is available.
2. Skip a frame more than 0.06 below the subject peak. For uncolored subjects accept a gap up to 0.02, or up to 0.04 if the frame also scores at least 1.75 standard deviations above the eligible query mean.
3. Otherwise check a 512-pixel preview with Grounding DINO. Require a box score of 0.15, raised to 0.60 above a 0.04 gap. A named subject color must occupy at least 5% of the same qualifying box. Spend at most two detector calls per query. Later frames can still qualify through inexpensive checks.

We chose these shared numbers on [seven calibration questions](evaluation/stage3-protocol.md). Search never reads review labels, answer files or manually selected time windows. The [review boxes](results/stage3/locations.json) are drawn separately after search. They cannot establish motion.

## Evidence and errors

| Group | Present / absent | Stage 2 correct | Stage 3 correct | Correct rejections | Genuine requests lost |
|---|---:|---:|---:|---:|---:|
| Calibration, Q02, Q03, Q05, Q07, Q11, Q14, Q16 | 5 / 2 | 5/7 | 7/7 | 2/2 | 0/5 |
| Remaining supplied questions, including Q18 and Q20 | 11 / 2 | 8/13 | 10/13 | 2/2 | 0/11 |
| Ten new questions, H01–H10 | 5 / 5 | 5/10 | 7/10 | 3/5 | 1/5 |

Q14 and Q16 were the two absent calibration requests. The other 13 were held out for initial evaluation and already known during optimization. We froze the extra questions and labels before testing. All examples share four familiar videos. The [new errors](docs/STAGE3.md#ten-new-questions) were a missed red knit hat and false matches for a dog and a shopping cart.

- **Q06** shows a plausible backpack at 14.5 s, half a second before the next labeled window. **Q12** is inside its window but the reach is ambiguous. We kept both judgments unchanged.
- **Q13** returns someone already standing at 44 s. A [separate temporal experiment](docs/STAGE3.md#deferred-work) identified the rise at 9.5 s and rejected the reversed motion. It is excluded from the score.
- **Q19** returns the table at 11 s. We compared the customer’s and seller’s hands across neighboring frames by eye. They come together at about 51.5 s. We marked the exchange present in [51, 52) and counted the returned time as wrong.

![Q19 at 11, 51 and 51.5 seconds. The hands meet in the last crop.](results/stage3/q19-review.jpg)

## Speed and limitations

The [index](results/stage3/index.json) holds 480 frames at 2 fps and occupies 44.99 MB including private JPEG previews. Detector calls fell from 33 to 12. Only Q08 moved, from 53.5 to 44.5 s. Both frames show the dispensers.

In the [three-pass benchmark](docs/STAGE3.md#timing-and-reproduction) the warm median fell from **1,132.6 to 258.9 ms**. The mean fell from 1,956.2 to 535.3 ms. The slowest queries still need the detector, with a 95th percentile of 1,706.1 ms. A separate CPU-only search had a 38.2 ms median and reproduced all 20 answers.

Changing one threshold at a time by 10% or 20% produced **15–17/20**. Raising the box cutoff by 10% lost the small hydrant and dispensers. We kept CLIP frozen. [Joint fine-tuning](docs/STAGE3.md#deferred-work) would require additional labeled footage, training and independent evaluation beyond the available time.

[Reproduction](README.md#setup-and-run) · [Sensitivity table](results/stage3/study/sensitivity.csv) · [Earlier notes](docs/STAGE2_NOTES.md) · [Credits](CREDIT.txt)
