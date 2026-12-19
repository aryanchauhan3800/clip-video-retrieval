# Stage 2 · Search for details

The original search returned the waiting room for Q11. The person bending over a bag was in the hallway. Two crops selected from changes in the scene moved the top result from **V1 at 1.5 s** to **V4 at 33.5 s**, during the bend.

![Q11 in V4. The person is upright at 25 s, bent over the bag at 33.5 s and upright again at 36 s.](results/stage2/q11-sequence.jpg)

These are magnified views of the same area for manual inspection. The [ranked frames](results/stage2/interactions.jpg) show the whole image. [Footage credits](CREDIT.txt)

## Results on all four videos

| Search method | Earlier questions | Added questions | Total | Q11 |
|---|---:|---:|---:|---|
| [Stage 1 baseline](results/stage2/baseline/answers.json) | 4/5 | 4/8 | 8/13 | V1 · 1.5 s |
| [Six fixed crops](results/stage2/equal-weight.json) | 3/5 | 5/8 | 8/13 | V1 · 1.5 s |
| [Two motion crops and scene context](answers.json) | 5/5 | 6/8 | **11/13** | V4 · 33.5 s |

We recorded [approximate time windows](evaluation/stage2.json) after inspecting the baseline and before testing changes. We then selected prompts and weights on these same clips. The counts measure agreement with our development labels. Performance on unseen videos is unknown.

- **What helped?** Rewording the full-frame prompt alone left Q11 in V1. Giving motion crops 75% weight found the bend even with the original wording. The two prompts also recovered Q01 and Q10 in the final comparison.
- **What did the time windows miss?** [Q03](results/stage2/review/q03-cycle.jpg) counts as a hit, but 37.5 s catches the rider just before leaving view. The ride between parked cars is clearer at 34.5 s. [Q06](results/stage2/review/q06-backpack.jpg) counts as a miss even though the backpack is clearly on the bench at 14.5 s. Our next window starts at 15 s.
- **Which actions are uncertain?** Q12 counts as a hit, though the arm movement could be a gesture. Q13 misses the rise from the chair. The person is already standing. The [frame review](docs/STAGE2.md#regressions-and-ambiguous-matches) explains each judgment and preserves the original 11/13.
- **What did it cost?** We kept the same 480 samples and tripled the image vectors. The index grew from 992,476 to 2,974,400 bytes. In a back-to-back repeat, build time rose from 15.7 to 31.4 s and median warm search from 9.6 to 28.0 ms.

[Paired earlier questions](results/stage2/original.jpg) · [Small objects](results/stage2/objects.jpg) · [Interactions](results/stage2/interactions.jpg) · [Methods and costs](docs/STAGE2.md) · [Stage 1 and Q05](docs/STAGE1.md)
