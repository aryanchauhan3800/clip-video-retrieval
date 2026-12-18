# Stage 1 agent log

| Instruction to Codex | Check | Decision |
|---|---|---|
| Build a reusable CLIP index. | With renamed clips and footage removed, a fresh search reproduced the five timestamps. | Keep the saved index and filename-based IDs. |
| Investigate why Q05 returned a bus. | Reversing “after” to “before” still gave 49 s with action-only search. | Estimate event intervals and constrain the target search. |
| Verify that event order changes selection. | With the same walk on both sides of a crossing in a replay, temporal search picked 1 s before and 61 s after. | Keep the timing rule and exclude the replay from the hit counts. |
| Verify that search runs independently of evaluation. | A clean folder with only the three runtime modules, index and queries reproduced all five answers and scores using cached weights. | Keep labels and the replay in evaluation only. |
| Check the deliverables from a clean export. | Rebuilding the index and rerunning both search and contact sheet generation reproduced all five answers and every contact sheet pixel. | Keep the generated files and document the remaining false match. |
