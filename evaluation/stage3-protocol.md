# Rejection protocol

Freeze the Stage 2 output on all 20 questions first. Reuse the 13 existing
windows in stage2.json, with seven additional visual judgments in stage3.json.
A null video means no matching evidence was seen. These are local judgments.
The footage and baseline have already been reviewed, so this is a development
comparison on familiar videos.

Use Q02, Q03, Q05, Q07, Q11, Q14 and Q16 to choose the rule. They include
small targets, order, a low scoring positive, a false action in a plausible
scene and a wrong attribute. Freeze the rule before measuring the other 13.
Do not use IDs, file names, time windows or these files to make predictions.

Compare always returning a frame, a single score cutoff, a standardized
peak and verification of shortlisted candidates. Report missing requests
rejected and real requests rejected independently of timestamp accuracy.
For timing, match video and half-open windows [start, end). Inspect borderline
frames separately. An incorrect time for a real event is still a retrieval
error even if the system correctly predicts that the event exists.

## Rule selected on seven questions

Use a second CLIP prompt for the main noun. The first five genuine top frames
were at most 0.027 cosine below the noun peak. The indoor cyclist candidates
were at least 0.061 below it, although the detector assigned up to 0.512 to
people in the gym. Use 0.04 as the gap limit, with a strong box (0.60) able to
override a larger gap. Allow a fast path within 0.02 for uncolored targets.
Otherwise use a 0.15 box floor, loose enough for the small hydrant (0.213).
Require 5% of pixels in a qualifying box to match an explicit subject color.
The top white coach box had 8% white pixels, while the top school bus box
had no bright yellow pixels. These are rounded engineering choices on very
few examples. For actions, discount a peak when every available neighbor
within one second falls below that clip's median eligible score.

For score-only controls, choose a cutoff at a calibration value or just
above the maximum. Maximize balanced accuracy of presence and absence,
breaking ties in favor of retaining more positives. Use the same procedure
for a standardized peak. Keep all constants fixed for the evaluation split.
