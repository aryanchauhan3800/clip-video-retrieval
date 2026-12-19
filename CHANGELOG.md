# Changelog

## Stage 4 · Local review

- Preserved the submitted Stage 3 run on all 24 questions and archived its original 20-query answers, queries and contact sheet.
- Added relative position, crossing, posture and walking checks over saved frames. Added direction and reverse-order controls. Local hits rose from 18 to 22 of 24.
- Reused detector proposals across repeated searches. Measured the same Stage 4 search with and without reuse and saved cold and per-query timings. See the [report](docs/STAGE4.md).
- Added query-derived contrast and checks for object support and handoffs using stored previews. The [two changes](results/stage4/interaction.jpg) brought the local count to 24/24. Kept the previous answers and timings for comparison and added a timestamp-shift control.
- Expanded full-frame and crop search, checked local activity and image content, and guarded against background matches after time filtering. Kept all 24 supplied answers. Earlier development questions improved from 7/15 to 15/15. A separate frozen check improved from 7/16 to 9/16. [Results, errors and costs](docs/GENERALIZATION.md).
- Added a [two-page report](docs/STAGE4.pdf) with two timestamped failures and a controlled cache comparison for the final search. Saved both runs with individual timings and evidence. No change to search or answers.

## Stage 3

- Froze six additional questions and labels in `783afb3`. Froze the revised search in `47f90d6` before running them. It rejected three absent targets, kept the construction lift and missed the ATM and basketball hoop.
- Added WordNet material and group parsing, required boxes for concrete subjects and compared ambiguous regions with common object names. Preserved the earlier search as `--fast-verifier` and the detector-only control as `--object-verifier`.
- Recorded the original 7/10 separately from the 10/10 development retest. All 20 supplied answers stayed the same. Added matched timing, margin sensitivity, a review of the actual crops and new comparison sheets.

- Preserved the original five-candidate verifier and froze ten extra questions and judgments before optimization. Both verifiers scored 17/20 on the supplied questions and 7/10 on the extra questions.
- Added a shared two-call detector budget, conditional verification and a 512-pixel detector input. Preserved the 768-pixel review previews. Added load errors with model revisions and a flag to replay the original verifier.
- Rebuilt Q08 images for the new 44.5 s timestamp. Added a gallery for the ten new questions, including false matches. Recorded calibration controls, threshold sensitivity, matched latency tests, CPU results, isolated search and a local clone check.
- Summarized the measured rejection experiments and their failure cases. Documented the separate chair-rise diagnostic and why we deferred joint CLIP fine-tuning with hard negatives.

- Added optional post-search object localization, a box toggle and zoom to the marked region. Regenerated the contact sheet and all five paired sheets. The original predictions are unchanged.

- Froze the submitted Stage 2 ranker on 20 queries and recorded seven calibration queries before implementing rejection. Preserved the 13-query answers, contact sheet and experiments under Stage 2.
- Stored 768-pixel previews in the local index. Added subject-only comparisons, open-vocabulary detection, color checks and nearby frame checks. The default search can return `NOT_FOUND`. Use `--no-rejection` to reproduce Stage 2.
- Compared always returning a frame, a score cutoff, a standardized peak and verification. Added all paired frames, the Q19 handoff review, decision traces, tests and a local zoomable gallery generator.

## Stage 2

- Saved the submitted baseline on four videos and 13 questions before changing search.
- Compared six fixed crops with two motion-based crops per frame. The default uses motion crops for ordinary search and preserves full-frame ordering. Existing full-frame indexes still load.
- Added paired frames, prompt and weight controls, timing repeats and five offline tests. Updated the contact sheet, credits and documentation. The two-video results remain available at the submitted Stage 1 commit.
- Documented the visual review of all 13 top results with additional frames for disputed cases. Kept the original time windows, predictions and scores.
- Added the two Q11 results side by side, distinguished the later Q04 example from the returned frame and kept the submitted Stage 1 images with their original links.
- Compared Stage 2 at 1 and 2 fps on the same four clips. Saved timings, per-query results and the Q13 rankings. Kept 2 fps and the original answers.
- Repeated warm search in one process, saved the raw measurements and clarified prompt generation, motion limits, scoring uncertainty and the reason for keeping 2 fps.
- Added the offline experiment script and per-query predictions for prompt, weight and crop comparisons. Eight crops traded Q01 for Q06 at the chosen settings. Retrieval and the submitted answers are unchanged.

## Stage 1

- Built timestamp-based MP4 sampling, a persistent CLIP index, search and a contact sheet.
- Added per-video event intervals after the action-only search failed the reversed Q05 check. Kept both baselines accessible by CLI flag.
- Compared 1, 2 and 4 fps on 20 development questions. Added a replay check, Q05 timeline, timing reports and offline tests.
- Separated the brief notes, setup commands and evaluation protocol. The contact sheet now defaults to `contact_sheet.png`. Refreshed the action-only timing log using the current CLI. Retrieval and saved answers are unchanged.
