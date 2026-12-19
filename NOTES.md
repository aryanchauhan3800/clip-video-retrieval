# Stage 2 · Finding small objects and actions

On the same four videos and 13 questions, the number of matches inside our review windows rose from **8 to 11**. We ran the submitted Stage 1 code before changing search. The original Stage 1 submission itself covered two videos and five questions.

## Q11 · What changed the result?

> Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor.

| Stage 1 code · V1 at 1.5 s | Stage 2 · V4 at 33.5 s |
|---|---|
| ![People in dark coats and bags in the waiting room](results/stage2/review/q11-baseline.png) | ![A person bends over a floor bag beside the snack table in the hallway](results/stage2/review/q11-motion.png) |
| The waiting room has coats and bags. Nobody is bending over a floor bag. | The person bends over the bag. [Nearby frames](results/stage2/q11-sequence.jpg) help verify the bun and shoes. |

We suspected that shrinking the whole frame to 224 pixels across made the hands and bag hard to distinguish. We predicted that a closer view would favor the bend. Six fixed crops still picked the waiting room and lost Q04. We then centered two crops on areas that changed against the preceding 12 seconds. CLIP scored the full scene (25%) and the best crop (75%). This recovered Q11 even with the original wording. Q05 kept the Stage 1 ordering rules.

| Method | Q01–05 | Q06–13 | Total |
|---|---:|---:|---:|
| [Stage 1 code](results/stage2/baseline/answers.json) | 4/5 | 4/8 | 8/13 |
| [Six fixed crops](results/stage2/equal-weight.json) | 3/5 | 5/8 | 8/13 |
| [Two motion crops and scene context](answers.json) | 5/5 | 6/8 | **11/13** |

We kept the [time windows](evaluation/stage2.json) fixed across methods. We chose prompts and weights on these four clips, so these counts describe our development set. On an Apple M2 with MPS, a repeat run took 15.7 s to build the baseline and 31.4 s for Stage 2. Index size grew from 0.99 to 2.97 MB and median warm search from 9.6 to 28.0 ms.

## Q04 · The pink bench by the window

> Find a person seated on a pink or red bench near a window.

![The same pink bench at 25.5 s, 40.5 s and 59 s in V1](results/stage2/review/q04-bench.jpg)

In V1 the baseline chose **25.5 s** and Stage 2 chose **40.5 s**. Both show a person seated on the pink bench near the window. At **59 s** a second person sits directly beneath the window. That clearer example is for review only. The query allows either seat.

## Where the score needs context

- [Q03](results/stage2/review/q03-cycle.jpg) caught the cyclist at 37.5 s, just before leaving view. At 34.5 s the rider is more clearly between parked cars.
- [Q06](results/stage2/review/q06-backpack.jpg) shows the backpack at 14.5 s. Our next window starts at 15 s, so the automatic check counted a miss.
- [Q12](results/stage2/review/q12-reach.jpg) counted as a hit, though the reach is ambiguous.

## Why we kept 2 fps

We rebuilt the Stage 2 index at [both sampling rates](docs/STAGE2.md#why-we-kept-2-fps). At **1 fps** the index was half the size and took 18.2 s to build, but only **10/13** results matched our windows. At **2 fps** it took 33.7 s and matched **11/13**. The higher rate kept Q10 and Q11. At 1 fps we gained Q06, where the backpack was already visible at both rates.

**Q13 asks for the moment someone gets up.** At 1 fps we sampled 9 s and 10 s, skipping the [rise at 9.5 s](results/stage2/sampling/q13-frames.jpg). At 2 fps that frame [ranked fifth out of 480](results/stage2/sampling/q13-top5.csv). Both runs chose 44 s, when the person was already standing. We kept 2 fps to preserve brief actions for ranking. Q13 remains a miss.

[All 13 judgments](docs/STAGE2.md#regressions-and-ambiguous-matches) · [Before and after Q01–05](results/stage2/original.jpg) · [Q06–09](results/stage2/objects.jpg) · [Q10–13](results/stage2/interactions.jpg) · [Tests and reproduction](docs/STAGE2.md#reproduction) · [Stage 1](docs/STAGE1.md) · [Credits](CREDIT.txt)
