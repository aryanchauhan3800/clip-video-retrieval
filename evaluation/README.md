# Manual review protocol

These 20 additional prompts and time windows were written from visual inspection of the two supplied videos before running the prompt set. They are development checks on familiar footage. Several descriptions share the same event. There is no independent test set.

One hit requires the right video and a returned timestamp in any listed half-open interval [start, end) in seconds. The labels approximate visible evidence, exclude clear occlusions and can miss valid alternatives near boundaries. S01–S10 cover scene and action descriptions. T01–T10 include ordering. T01/T02, T03/T04 and T08/T09 request the same target on opposite sides of an event. Count a pair only if both answers hit. References to passing vehicles refer to the foreground lane.

Score full-query CLIP, the earlier approach that drops timing words, and the temporal search on the same inputs. Compare 1, 2 and 4 samples per second. Keep these labels separate from indexing and inference. Inspect Q01–Q05 separately.
