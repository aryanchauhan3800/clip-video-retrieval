# Changelog

## Stage 1

- Added timestamp-based sampling, a persistent CLIP index, exact text-to-frame search and a reproducible contact sheet.
- Recorded the full-query baseline and the effect of isolating the requested action for before/after queries.
- Added offline tests and recorded indexing and query timings.
- Tested Q05 with “before” and “after” and documented why the action-only approach returned the same frame for both.

### Temporal search and evaluation

- Added per-video event windows for before, after and once queries using the original CLIP index. Kept both baselines available through CLI flags.
- Added a 20-query comparison across 1, 2 and 4 fps, a repeated-target diagnostic, a Q05 timeline and per-query warm timings.
- Checked video start times, covered nonzero origins and added tests for order, gaps, multiple references and clip isolation.
- Documented MLLC and Moment-DETR as research options for learning event context and boundaries. No model changes were made in that review.
