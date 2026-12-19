# Stage 4 · Repeated search and event timing

[Two-page report with frames](STAGE4.pdf) · [24 answers](../answers.json) · [Contact sheet](../contact_sheet.png) · [Agent log](../AGENT_LOG.md) · [Experiments and future work](EXPERIMENTS_AND_FUTURE_WORK.md) · [Run the tests](../README.md#reproduce-stage-4)

**New requests got slower.** Extra visual checks raised the median on [16 fresh requests](../results/stage4/generalization/fresh-stage-comparison.csv) from 0.98 s in Stage 3 to 3.91 s in Stage 4. The cache speeds up repeated detections only. The 32.0 ms median applies to repeats of the public questions.

**The submitted Stage 3 search met 18 of 24 local judgments.** Position and movement checks raised that to 22. Checking object placement and handoffs brought the result to 24. All four absent requests stayed rejected. After we froze the final search, it answered **9 of 16 fresh questions** correctly on the same footage. The system leaned toward rejection. It rejected 5 of 6 absent requests and found only 4 of 10 real targets. We have no results on unseen videos.

## Measuring the detector bottleneck

Grounding DINO repeatedly located the same objects in the same previews. We cached its raw proposals in memory, using the RGB pixels, dimensions and ordered labels as the key. We retain up to 96 entries. Every search still encodes the query, ranks candidates and verifies evidence.

| Search | Launch to first answer | First pass | Warm median | Warm p95 |
|---|---:|---:|---:|---:|
| [Stage 3 reference](../results/stage4/baseline/measurements.json) | 11.87 s | 23.11 s | 571.1 ms | 1,274.2 ms |
| [Final code, cache off](../results/stage4/generalization/uncached/measurements.json) | 9.35 s | 43.80 s | 678.7 ms | 5,056.8 ms |
| [Final code, cache on](../results/stage4/generalization/measurements.json) | 8.15 s | 38.64 s | 32.0 ms | 342.4 ms |

**Controlled test.** Only the detector cache setting changed between the last two runs. All 24 answers and first-pass evidence traces matched. All 186 repeat detector requests hit the cache. Memory use increases and the cache starts empty in every new process. The extra visual checks make the first pass slower than Stage 3. The [16 fresh questions](../results/stage4/generalization/extra-timings.csv) took a median 3.91 s each in one pass.

**Method.** Same Apple M2, public questions in the same order, CLIP ViT-B/32 on MPS and Grounding DINO Tiny on four CPU threads. Cold start includes loading local weights and the index. First pass measures the 24 requests after loading. We excluded it from warm statistics, then timed 72 calls over three passes, including feature extraction, ranking and verification. We synchronized MPS before and after each call. We excluded file output and used nearest-rank p95. [Uncached timings](../results/stage4/generalization/uncached/timings.csv) · [Cached timings](../results/stage4/generalization/timings.csv)

**Index.** Both builds produced identical files of 44,994,073 bytes for 480 frames at 2 fps across four videos. Each sample keeps embeddings for a full frame and two motion crops at 224 px, plus a JPEG preview up to 768 px. The [Stage 4 build](../results/stage4/index.json) took 28.88 s, or 32.73 s with model loading. Stage 3 took 31.40 s and 36.44 s respectively. With one build per stage and unchanged indexing code, we treat the difference as timing noise.

## Two failures on fresh questions

### R11 · A football on the gym floor in front of the bleachers

Search returned **V3 at 52.5 s**. The frame shows the court, bleachers and drinks table. There is no football. The detector marked a 5 × 5 pixel patch near a person’s head in a 512 × 288 preview. The stability check likely accepted it because the crop provided too little context. We would expand the crop, check for contact with the floor when the query requires it, and compare false alarms on empty courts with misses on real balls.

### R16 · The attendant in blue rising from a chair

Search returned **`NOT_FOUND`**, so there was no returned timestamp. In **V4**, the attendant is seated at **9 s**, rising at **9.5 s** and upright at **10 s**. The five candidates included 10 s. The verifier saw 9.5 s as a neighboring frame but could never select it as the answer. We would let both half-second neighbors compete as transition times, then check whether the search recovers short movements while still rejecting people who remain standing.

[See the marked false detection and the three posture frames on page 2](STAGE4.pdf#page=2)

## Earlier errors corrected on the supplied questions

**Q22 · V2, 16.5 s to 19 s.** The bus was visible but had not reached the orange lift. The new check located the lift at 18 s and verified the moving bus covered its position at 19 s, before the estimated cyclist appearance at 28.5 s. Overlap in the image approximates depth.

**Q19 · V4, 11 s to 51.5 s.** Stage 3 found the table too early. Comparing the request with a description of the scene moved the reach from rank 15 to 6. Local motion suggested additional frames. We checked for a hand between two people, then for separation at 50.5 and 52.5 s. Their hands meet at 51.5 s. An actual transfer remains uncertain.

**Decision on the AI suggestion.** We changed the proposal to use contrastive ranking broadly. Applied alone it reduced hits from 12 to 11 on 14 eligible queries. We kept it for interaction shortlists and required visible evidence. We accepted the suggestion to use nearby frames. Both [reverse-order tests](../results/stage4/replay.json) rejected the action played backward. We kept both encoders frozen. The deadline and four short clips left too little scope to train and validate on independent footage. [Deferred training experiment](STAGE3.md#proposed-clip-fine-tuning)

## Other decisions and limits

| Query | Evidence and caveat |
|---|---|
| Q06 | The backpack was visible at V1, 14.5 s, half a second outside one review window. At 52 s the pattern matched more strongly and the bag stayed on the bench. |
| Q12 | V3, 53.5 s counted under the existing label. The reach toward the drinks remains borderline. |
| Q13 | V4, 44 s showed a standing person. At 9.5 s the person is rising between sitting at 9 s and standing at 10 s. |
| Q21 | A rejected candidate at V2, 40.5 s showed the pedestrian on the right. At 49 s the person is left of the red SUV. |
| Q23 | V4, 35 s showed the bag near the feet. At 38 s the customer is upright with the bag near the shoulder. Strap contact is uncertain. |
| Q24 | V3, 54.5 s stayed unchanged. The walker moves left while someone in light blue was already at the table a second earlier. Exact arrival time is uncertain. |

[All comparisons](../results/stage4/comparison.csv) · [Position and movement](../results/stage4/changes.jpg) · [Interactions](../results/stage4/interaction.jpg) · [Posture sequences](../results/stage4/transitions.jpg) · [Q21 to Q24](../results/stage4/new-queries.jpg)

Hand-written rules select checks from the text. Search contains no hardcoded query IDs, clip names or answer timestamps. All 78 unit tests passed. The [isolated search](../results/stage4/generalization/isolation.txt) reproduced all 55 decisions after renaming clips and queries, reversing query order and shifting timestamps by 7.25 s. The 15 development questions improved from 7 to 15 after tuning. On the separate fresh set, the initial and revised Stage 4 versions scored 7 and 9 out of 16. [All seven misses and further experiments](GENERALIZATION.md)

[Historical interaction study](INTERACTIONS.md) · [Earlier timing runs](../results/stage4/interaction/before/measurements.json) · [Initial interaction timings](../results/stage4/measurements.json)
