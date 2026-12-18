# Stage 2 experiment

## Frozen baseline and prediction

Before changing the code, we ran [the submitted Stage 1 commit](https://github.com/aryanchauhan3800/clip-video-retrieval/commit/7749374af4f599ede640e8ca34fb94776ec1c3a9) on all four videos at 2 fps and all [13 questions](../results/stage2/queries.json). The [original predictions](../results/stage2/baseline/answers.json) and timing logs are saved separately. After inspecting those predictions and the original footage, we recorded [approximate review windows](../evaluation/stage2.json) before running any new method. This is a development comparison on known footage.

**Miss and prediction.** For Q11 the baseline returned V1 at 1.5 s. The waiting room has dark coats and bags, but the requested bend over a bag on the floor occurs in the hallway in V4. At 25 s the person is upright, at 27-35 s the person bends over the bag and by 36 s stands up again. A 1920-pixel-wide view shrunk to 224 pixels gives the hand and bag little space. Our prediction is that scoring overlapping local crops alongside the full frame will move Q11 into V4 during the bend. A correct clip with an upright pose still counts as a miss.

**Risk.** Crops may exclude nearby objects that disambiguate the scene. Compare all five earlier prompts against the same four-video baseline. Adding the hallway already moved Q01 from V1 to V4 before any change to the algorithm. Keep the frozen temporal path as a control for Q05.

## First experiment

Six overlapping crops cover the image, with three along its longer dimension. Each spans 40% of that dimension and 64% of the shorter one. The [equal-weight trial](../results/stage2/equal-weight.json) averaged the best crop cosine with the full-frame cosine at the same timestamp. Ordered queries kept their full-frame path. This scored 8/13, tying the baseline. Q10 improved to V3 at 8.5 s, but Q04 moved from the waiting room to gym seating. Q11 still returned the waiting room. Among V4 frames its highest score was at 33.5 s during the bend, suggesting that the cross-video distractor remained the problem.

Next prediction: on these fixed-camera clips, centering an extra crop on a changing region may separate bending over a bag from the stationary bags in the waiting room. Motion alone could favor a passing person instead. We will check top-ranked frames against the same windows.
