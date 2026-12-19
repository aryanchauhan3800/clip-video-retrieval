# Agent log

## Stage 4

| Instruction to Codex | Check | Decision |
|---|---|---|
| Preserve the previous search before making changes. | Ran the submitted commit on all 24 public queries and rebuilt an identical index. | Keep answers, trace and measurements under [baseline](results/stage4/baseline). |
| Try neighboring frames for movement. | The blue shirt is seated at 9 s, rising at 9.5 s and upright at 10 s. Both posture excerpts failed in reverse. | Accept the idea for transitions. Use simultaneous positions for a simple left/right relation. |
| Check for hardcoded answers. | Renamed clips and queries, reversed input order, removed access to the original videos and review labels. All 24 answers matched. | Keep the hand-written language and geometry rules visible. Record the distant pedestrian in the extra right-side probe. |
| Improve repeated search before adding interaction checks. | All 24 predictions and traces matched with proposal reuse on and off. Repeated median fell from 1,000.8 to 31.2 ms. | Cache only raw detector proposals. Disclose first-pass cost and memory use. |
| Combine contrast with interaction checks without hardcoding answers. | Two answers moved into the original windows. A close-up revealed a bystander’s hand in the first overlay. After the geometry fix, the marker covers the reach. | Compare all 24 against the previous local run. Use `--no-interactions` to disable the slower checks. |
| Check the result with different wording and absent requests. | The wrong bench color exposed a false detection on a seated person. The full crop description scored below the plain noun. | Added a shared attribute comparison. Report [these retests](docs/INTERACTIONS.md) separately. |
| Generalize beyond the original questions. | Recorded 7/15 on the earlier search, inspected markers and kept the windows fixed. The retest scored 15/15. | Freeze the search and label 16 different questions before comparing either version. |
| Test the frozen version. | The drawing and exchange improved. Six targets were missed and a football was falsely accepted. | Keep the [7/16 to 9/16 comparison](docs/GENERALIZATION.md) separate from tuning and report the slower long-running queries. |
| Check dependence on specific IDs and timestamps. | All 55 answers matched in an isolated search with renamed inputs and times shifted by 7.25 s. | Record this separately from evidence about new questions. |
| Repeat the cache test on the frozen search. | Four passes per setting. All 24 result records and evidence traces matched. Median repeat time fell from 678.7 to 32.0 ms. | Retain bounded proposal reuse. Report first-pass and new-question costs separately in the [two-page report](docs/STAGE4.pdf). |
| Separate new-query cost from cache reuse and investigate two remaining errors. | Replayed Stage 3 on the same 16 fresh requests. Checked the R11 box at 52.5 s and R16 posture sequence at 9–10 s. | Report the slowdown, keep the labels frozen and document both proposed tests in the [report](docs/STAGE4.md). |

## Stage 3

| Instruction to Codex | Check | Decision |
|---|---|---|
| Preserve the starting point and verify the new requests. | Reproduced all 20 original answers. The Q19 handoff is visible around 51 s even though search returned 11 s. | Separate presence from timing and freeze seven calibration examples. |
| Test a cutoff and a standardized peak. | The two controls rejected 11 and 10 of the 11 evaluation positives. A gym scene scored above an actual outdoor cyclist. | Compare subject evidence independently of the scene. |
| Verify small objects and their colors. | The detector scored the white coach at 0.883 for school bus, with zero bright yellow pixels in its top box. The small red hydrant was the second box. | Check the color within each qualifying box and keep multiple box proposals. |
| Review all 20 predictions without using IDs. | A separate process received only runtime code, cached models, the renamed index and reversed queries with new IDs. All 20 results matched after mapping back. | Keep the general rule. Record the slower search and the unresolved Q13 and Q19 timing errors. |
| Point out the target in the returned frames. | Ranking the Q13 boxes by the word “person” alone selected the chair. The blue shirt cue moved the box to the standing person. Reviewed all 16 overlays and verified that all four rejections are unmarked. | Keep localization separate from search and mark the Q19 table as context only. |
| Freeze ten unseen prompts and inspect every result. | Both verifiers scored 7/10. The hat was missed and two absent objects were returned. | Retain all three failures and keep the settings frozen. |
| Reduce the cost of verifying candidates. | Tested candidate limits, early decisions, two image sizes and three prompt templates. Stopping at rank two lost the sign. | Keep inexpensive checks on five, allow two detector calls at 512 pixels and report warm and CPU-only timings. |
| Stress-test numerical choices. | Across 28 one-variable changes, the score ranged from 15 to 17. A 10% higher box cutoff lost the hydrant and dispensers. | Document the sensitivity and avoid retuning on the evaluation set. |
| Check reproducibility and output format. | A clean local clone rebuilt the index and reproduced all 20 answers. Renamed inputs and CPU-only search also matched. | Pin both weight revisions and fail clearly for missing weights. |
| Check compound object descriptions. | A manual substitution of “hat” diagnosed the earlier “knit” error. Tested materials, groups and compound nouns with other examples. | Use the tagger and WordNet at runtime. Keep the probe outside search. |
| Test mandatory boxes and label competition. | Boxes alone still admitted both a dog and a cart. The cart led its closest rival by 0.00673. | Use a shared 0.01 lead for ambiguous uncolored boxes and report the tuning and cost. |
| Check the revised rule on fresh questions. | Three correct rejections, one correct frame and two real objects lost on six frozen prompts. | Keep the failures, show the actual detector crops and leave the rule unchanged. |
| Test whether order matters for the chair rise. | The isolated prototype rejected reversed motion. | Keep it on a separate branch and exclude it from Stage 3 results. |
| Document the idea of aligning text and image embeddings. | Checked the illustrative cosine scores against the example vectors and the objective in Figure 3 of the CLIP paper. | Defer [hard-negative training](docs/STAGE3.md#proposed-clip-fine-tuning) given the four short clips and the deadline. Both encoders stayed frozen. |

## Stage 2

| Instruction to Codex | Check | Decision |
|---|---|---|
| Run the frozen search on all four clips before editing. | The hallway displaced Q01 and Q11 selected the waiting room. | Save the baseline and record review windows and a prediction for Q11. |
| Test larger views of small actions. | Six fixed crops helped Q10 but lost Q04 and missed Q11. | Keep that trial and test two crops centered on changes in the scene. |
| Separate the effect of wording from that of the crops. | The original wording plus motion crops found Q11 at 33.5 s. A new scene prompt alone still picked V1. | Keep both controls and show the bend in adjacent frames. |
| Rebuild the two indexes and check failures. | The answers and scores repeated. Q06 was visibly plausible outside its window and Q13 showed standing. | Keep the labels fixed and report both misses and the extra cost. |
| Check borderline results against nearby frames. | Q03 catches the rider just before leaving view. Q06 shows the backpack 0.5 s before its window. Q12 is ambiguous and Q13 misses the rise. | Link the evidence and separate visual judgments from the fixed 11/13 count. |
| Compare the Q11 failure and review the later Q04 seat. | Checked both top frames against the saved answers. The second sitter at 59 s is closer to the window. | Show the later view as context and keep 40.5 s as the Stage 2 answer. |
| Test whether 1 fps saves work and fixes Q13. | Rebuilt both indexes. At 1 fps we skipped the rise at 9.5 s. At 2 fps it ranked fifth. Both selected 44 s. | Keep 2 fps for Q10 and Q11, record Q13 as a miss and propose checking nearby poses. |
| Recheck inconsistent timing and disputed labels. | Rotated three indexes through one process. Each reproduced its saved answers over 390 timed queries. | Use one warm median per configuration. Keep 11/13 and explain how two judgments affect it. |
| Check all experiments before locking the snapshot. | Replayed the prompt, weighting and crop comparisons. All 208 predictions across 16 crop settings matched the earlier run. At 75% with two prompts, eight crops gained Q06 and lost Q01. | Keep two motion crops, publish the failed trials and leave the original answers unchanged. |

## Stage 1

| Instruction to Codex | Check | Decision |
|---|---|---|
| Build a reusable CLIP index. | With renamed clips and footage removed, a fresh search reproduced the five timestamps. | Keep the saved index and filename-based IDs. |
| Investigate why Q05 returned a bus. | Reversing “after” to “before” still gave 49 s with action-only search. | Estimate event intervals and constrain the target search. |
| Verify that event order changes selection. | With the same walk on both sides of a crossing in a replay, temporal search picked 1 s before and 61 s after. | Keep the timing rule and exclude the replay from the hit counts. |
| Verify that search runs independently of evaluation. | A clean folder with only the three runtime modules, index and queries reproduced all five answers and scores using cached weights. | Keep labels and the replay in evaluation only. |
| Check the deliverables from a clean export. | Rebuilding the index and rerunning both search and contact sheet generation reproduced all five answers and every contact sheet pixel. | Keep the generated files and document the remaining false match. |
