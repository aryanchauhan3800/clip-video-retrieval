"""Offline comparison of Stage 2 crops, prompts and ranking weights."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from evaluate import hit
from main import read_queries, search
from regions import view_prompts
from retrieval import Encoder, Index
from temporal import parse_order


def prompts(text):
    scene, video = view_prompts(text)
    caption = re.sub(r"^(?:find|show)(?: me)?\s+", "", text.strip(), flags=re.I).rstrip(".")
    parts = re.split(r"\s+(?=\w+ing\s+(?:on|in|from|toward|to|over|up|down|across|"
                     r"under|at|through|between|behind|near|out)\b)", caption, maxsplit=1)
    action = "a person " + parts[1] if len(parts) == 2 else caption
    return dict(raw=text, caption=caption, photo=f"a photo of {caption}.", scene=scene,
                video=video, cctv=f"a CCTV image of {caption}.",
                building=f"a photo of {caption} in a building.",
                action_photo=f"a photo of {action}.", action=action, subject=parts[0],
                subject_photo=f"a photo of {parts[0]}.", action_video=f"a video of {action}.")


def variants(text, encode, grid, motion):
    # Each row has the full scene, six fixed crops, then the two motion crops.
    scores = {}
    for name, prompt in prompts(text).items():
        vec = encode(prompt)
        scores[name] = np.column_stack((grid.vectors @ vec, grid.tiles @ vec, motion.tiles @ vec))
    for wording, full, local in (("raw", scores["raw"], scores["raw"]),
                                 ("templates", scores["scene"], scores["video"])):
        fixed = local[:, 1:7].max(axis=1)
        moving = local[:, 7:].max(axis=1)
        for method, crop in (("fixed", fixed), ("motion", moving),
                             ("both_max", np.maximum(fixed, moving)),
                             ("both_avg", (fixed + moving) / 2)):
            for weight in (.5, .75):
                yield "crops", wording, method, weight, (1 - weight) * full[:, 0] + weight * crop

    def grid_blend(s, weight=.5):
        return (1 - weight) * s[:, 0] + weight * s[:, 1:7].max(axis=1)

    for name, s in scores.items():
        yield "prompt", name, "fixed", .5, grid_blend(s)
        if name in {"raw", "caption", "scene", "video", "cctv", "action", "action_video"}:
            moving = s[:, 7:].max(axis=1)
            yield "prompt", name, "motion", 1., moving
            yield "prompt", name, "motion", .5, .5 * (s[:, 0] + moving)
            yield "prompt", name, "both_max", .5, .5 * (s[:, 0] + s[:, 1:].max(axis=1))

    for scene, detail in (("cctv", "video"), ("cctv", "caption"), ("scene", "video"),
                          ("raw", "video"), ("cctv", "cctv"), ("caption", "caption")):
        for w in (.25, .5, .75, 1.):
            result = (1 - w) * scores[scene][:, 0] + w * scores[detail][:, 7:].max(axis=1)
            yield "pair", f"{scene}+{detail}", "motion", w, result

    def mean(*names):
        return np.mean([scores[name] for name in names], axis=0)

    ensemble = mean("caption", "photo", "scene", "video", "cctv")
    action = mean("action_photo", "action", "action_video")
    subject = mean("subject", "subject_photo")
    for name, s in (("raw", scores["raw"]), ("ensemble", ensemble)):
        for w in (0., .25, .5, .75, 1.):
            yield "weight", name, "fixed", w, grid_blend(s, w)
        change = s.copy()
        for clip in np.unique(grid.ids):
            mask = grid.ids == clip
            change[mask] -= s[mask].mean(axis=0)
        for k in (.25, .5, 1.):
            yield "boost", name, f"deviation_{k:g}", .5, grid_blend(s + k * change)
        for k in (.25, .5, 1., 2.):
            yield "boost", name, f"action_{k:g}", .5, grid_blend(s + k * action)
            yield "boost", name, f"contrast_{k:g}", .5, grid_blend(s + k * (action - subject))


def run(grid, motion, queries, encoder):
    for attr in ("ids", "times", "vectors", "fps"):
        if not np.array_equal(getattr(grid, attr), getattr(motion, attr)):
            raise ValueError(f"Indexes disagree on {attr}")
    if (grid.tiles is None or grid.tiles.shape[1] != 6 or motion.tiles is None
            or motion.tiles.shape[1] != 2 or motion.boxes is None):
        raise ValueError("Expected a six-crop grid and a two-crop motion index")
    methods, ordered = {}, {}
    for q in queries:
        if parse_order(q["text"]):
            ordered[q["id"]] = search(motion, [q], encoder)[0][0]
            continue
        for family, wording, method, weight, scores in variants(q["text"], encoder.text, grid, motion):
            i = int(scores.argmax())
            key = (family, wording, method, weight)
            methods.setdefault(key, {})[q["id"]] = grid.answer(q["id"], i, scores[i])
    for answers in methods.values():
        answers.update(ordered)
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("grid", "motion", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    queries = read_queries(Path("results/stage2/queries.json"))
    methods = run(Index.load(args.grid), Index.load(args.motion), queries, Encoder("auto"))
    # Apply development labels only after all predictions have been made.
    labels = {q["id"]: q for q in json.loads(Path("evaluation/stage2.json").read_text())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["family", "prompts", "method", "crop_weight", "id", "video",
                         "time_s", "score", "hit"])
        for key, predictions in methods.items():
            for q in queries:
                a = predictions[q["id"]]
                writer.writerow([*key, a["id"], a["video_id"], a["time_s"], a["score"],
                                 int(hit(labels[a["id"]], a))])


if __name__ == "__main__":
    main()
