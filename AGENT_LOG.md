# Stage 1 agent log

**Instruction.** Build a local baseline after the manual query review. Keep the review observations out of the retrieval code. Codex generated the implementation and ran the checks below.

**Check.** Rebuilt the index with alternative video names and a different path. Moved the video directory away, reversed the query order, changed the IDs and added a new coach-bus query. A new search process reproduced the original five timestamps and scores within 0.00001 with the corresponding renamed IDs. The new query returned the parking lot clip at 16.5 s. The index contained 240 unit vectors of length 512 at half-second intervals. Six offline tests also passed.

**Decision.** Keep the disk index and the exact cosine search. Inspection revealed that full-query CLIP returned a bus for the pedestrian question. Retain that result for comparison, use the requested action for single-frame scoring and document the outstanding event-order limitation.

**Follow-up check.** Codex changed only “after” to “before” in a separate copy of Q05. Both searches returned V2 at 49.0 s with the same score, 0.234407. That result is retained in [the action-only control](results/order-action-only.json).

## Temporal search revision

**Instruction.** Use the existing embeddings to solve Q05 dynamically and measure the effect of the sampling rate and time constraints.

**Verification.** Codex recorded 20 labeled queries before running them. At 2 fps the new search matched 18 windows compared with 12 for the earlier rule. All three order pairs passed. In a replay with the same pedestrian on both sides of the crossings, the first rule returned 1 s twice. Temporal search selected 1 s and 61 s. The original reversed prompt had no clear earlier walking event, so its 12.5 s result counts as a false match. The 14 offline tests passed.

**Decision.** Keep 2 fps for half-second sampling and retain both controls. Report the heuristic interval boundaries and the remaining failure on absent targets. The time windows belong to evaluation only.
