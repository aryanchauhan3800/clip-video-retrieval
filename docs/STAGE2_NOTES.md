# Stage 2 · Finding small objects and actions

On the same four videos and 13 questions, the number of matches inside our review windows rose from **8 to 11**. We ran the submitted Stage 1 code before changing search. The original Stage 1 submission itself covered two videos and five questions.

## Q11 · What changed the result?

> Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor.

| Stage 1 code · V1 at 1.5 s | Stage 2 · V4 at 33.5 s |
|---|---|
| ![People in dark coats and bags in the waiting room](../results/stage2/review/q11-baseline.png) | ![A person bends over a floor bag beside the snack table in the hallway](../results/stage2/review/q11-motion.png) |
| The waiting room has coats and bags. Nobody is bending over a floor bag. | The person bends over the bag. [Nearby frames](../results/stage2/q11-sequence.jpg) help verify the bun and shoes. |

We suspected that shrinking the whole frame to 224 pixels across hid the hands and bag. We predicted that a closer view would favor the bend. Six fixed crops tied the baseline and lost Q04. The final method centered two crops on areas that changed relative to the preceding 12 seconds. It scored the full scene (25%) and the stronger crop (75%) using [two templates derived from each query](../README.md#how-the-two-prompts-work). Q11 also worked with the original wording. Q05 kept the Stage 1 ordering rules.

| Method | Q01–05 | Q06–13 | Total |
|---|---:|---:|---:|
| [Stage 1 code](../results/stage2/baseline/answers.json) | 4/5 | 4/8 | 8/13 |
| [Six fixed crops](../results/stage2/equal-weight.json) | 3/5 | 5/8 | 8/13 |
| [Two motion crops and scene context](../results/stage2/answers.json) | 5/5 | 6/8 | **11/13** |

**What we ruled out.** Changing only the scene prompt reduced the count to 5/13. With two motion crops, an even split between scene and detail scored 8/13. Giving detail 75% found the bend and raised the total to 11/13. Adding six fixed crops still scored 11/13, trading Q01 for Q06. Averaging the two groups’ best scores dropped to 8/13. We kept two crops and the full scene. [All experiments, failures and lessons](STAGE2.md#experiment-results-and-lessons)

**We report 11/13 with [unchanged labels](../evaluation/stage2.json).** Q06 falls outside its window and Q12 falls inside. Varying only those two judgments gives **10–12/13**. Rejecting both gives 10, accepting either one gives 11, and accepting both gives 12. We chose prompts and weights on the same four clips, so these are development results.

**Cost and limits.** At 2 fps, the index grew from 0.99 to 2.97 MB and build time from 15.7 to 33.7 s. [Median warm search](STAGE2.md#cost) rose from 8.4 to 17.3 ms across 390 queries per method. Motion crops assume a mostly stationary camera and can overlook small objects that stay still.

## Q04 · The pink bench by the window

> Find a person seated on a pink or red bench near a window.

![The same pink bench at 25.5 s, 40.5 s and 59 s in V1](../results/stage2/review/q04-bench.jpg)

In V1 the baseline chose **25.5 s** and Stage 2 chose **40.5 s**. Both show a person seated on the pink bench near the window. At **59 s** a second person sits directly beneath the window. That clearer example is for review only. The query allows either seat.

## Where the score needs context

- [Q03](../results/stage2/review/q03-cycle.jpg) moved from 30.5 s to 37.5 s in the same crossing. Both count, but the second frame is near the right edge. At 34.5 s the rider is more clearly between parked cars.
- [Q06](../results/stage2/review/q06-backpack.jpg) shows the backpack at 14.5 s. Our next window starts at 15 s, so the automatic check counted a miss.
- [Q12](../results/stage2/review/q12-reach.jpg) counted as a hit, though the reach is ambiguous.

## Why we kept 2 fps

We built [one index per rate](STAGE2.md#why-we-kept-2-fps). At 1 fps, we halved storage and gained Q06 but lost Q10 and Q11. The net difference was **one question** (10/13 versus 11/13), too little to establish a general accuracy advantage. We kept **2 fps** for half-second coverage of short actions.

**Q13 still missed the rise.** At 1 fps the samples skipped [9.5 s](../results/stage2/sampling/q13-frames.jpg). At 2 fps it [ranked fifth of 480](../results/stage2/sampling/q13-top5.csv). Both rates returned 44 s, when the person was already standing. A future test could check the poses before and after the five best frames.

[All 13 judgments](STAGE2.md#regressions-and-ambiguous-matches) · [Before and after Q01–05](../results/stage2/original.jpg) · [Q06–09](../results/stage2/objects.jpg) · [Q10–13](../results/stage2/interactions.jpg) · [Tests and reproduction](STAGE2.md#reproduction) · [Stage 1](STAGE1.md) · [Credits](../CREDIT.txt)
