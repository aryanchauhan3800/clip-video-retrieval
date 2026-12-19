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
