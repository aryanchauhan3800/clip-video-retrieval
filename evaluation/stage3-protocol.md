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

## Speed and new questions

We inspected the footage and wrote ten new questions before running them.
[Prompts](fresh-queries.json) and [local judgments](fresh-labels.json) are
separate. Positives cover all four scenes and a brief walk. The five negatives
include color swaps, a cross-scene mix and missing objects or actions.
These questions test new wording and combinations on familiar footage.

For optimization, use only the seven original calibration questions for choices.
The old 13 have already been reviewed. Treat them as regression checks.
Compare smaller candidate budgets, an early decision on strong or weak subject
evidence, reduced detector resolution, and a second wording of the subject prompt.
Prefer preserving the calibration decisions and time hits, then reduce detector
work. Record the effect of independent threshold changes of 10% and 20% in
both directions. Freeze the selected implementation before searching the new
ten. Run the original and the selected verifier on them once each, with the
same saved index. Keep every prediction, including failures. Use the same
scoring definition for the new set and report it separately from the official 20.

### Frozen speed choices

On the seven calibration questions the original verifier used 13 detector calls.
A limit of one or two preserved the decisions. We chose two to give a second
candidate a chance if the first has a bad box. Keep five inexpensive CLIP
candidates available. Reject a candidate beyond a 0.06 subject gap, just
inside the weakest indoor cyclist gap. For uncolored targets within 0.04,
also accept a supported candidate at least 1.75 standard deviations above
the eligible mean. This rounds down the lowest genuine calibration peak
(1.76). Keep the original 0.02 shortcut. Named subject colors still require
a box. A change of the noun template from photo to video admitted the
indoor cyclist, so keep photo. The bare noun also separated these seven.

Use 512-pixel detector inputs for search. The seven answers survived the
change, including the hydrant. Over 35 paired previews the per-call medians
were 536 ms at 512 and 1,016 ms at 768. This is a small, ordered test on a
busy machine. The complete selected policy needed four calls. The tighter
budget and lower resolution can both miss objects. The 768-pixel previews
remain available for display. No threshold updates after this freeze.

## Second review cycle

H01–H10 are now development examples. Keep the first frozen 7/10 result and
all predictions at `a5af30d`. The new comparison will examine parsing,
mandatory checks for objects and competition between labels on a detected
region. Use a fixed general vocabulary, independent of the supplied clips.
Freeze settings in a local commit before running [six more questions](audit-queries.json)
against the same videos. [Separate visual labels](audit-labels.json) cover
three real objects and three negatives. Count all six including any misses.
Run the final policy once on this group, without changing it in response.

### Object policy freeze

Treat both Q01–Q20 and H01–H10 as known examples in this iteration.
The tagger and WordNet recover material modifiers and grouped subjects.
A concrete or unknown noun needs a detector box. Use the two calls first
on candidates at most 0.04 below the subject peak, retaining rank order
within each group. Apply the prior color check when the parsed subject
has a color. For other concrete subjects where the strongest qualifying
detection scores below 0.60, compare its tight detector crop with the
80 fixed COCO names, excluding lexical equivalents and broader terms.
Require a 0.01 cosine lead. We chose this round margin after examining
the development examples, including the cart, and will report sensitivity.
No time, location, answer, query ID or video ID is an input to these rules.
Do not adjust this policy using the six new judgments.
