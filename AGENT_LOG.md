# Stage 1 agent log

**Instruction.** Build a local baseline after the manual query review. Keep the review observations out of the retrieval code. Codex generated the implementation and ran the checks below.

**Check.** Rebuilt the index with alternative video names and a different path. Moved the video directory away, reversed the query order, changed the IDs and added a new coach-bus query. A new search process reproduced the original five timestamps and scores within 0.00001 with the corresponding renamed IDs. The new query returned the parking lot clip at 16.5 s. The index contained 240 unit vectors of length 512 at half-second intervals. Six offline tests also passed.

**Decision.** Keep the disk index and the exact cosine search. Inspection revealed that full-query CLIP returned a bus for the pedestrian question. Retain that result for comparison, use the requested action for single-frame scoring and document the outstanding event-order limitation.

**Follow-up check.** Codex changed only “after” to “before” in a separate copy of Q05. Both searches returned V2 at 49.0 s with the same score, 0.234407. The [case study](README.md#q05-case-study) separates this observed limitation from the proposed Stage 4 approach. The original queries and answers are unchanged.
