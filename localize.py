"""Locate visible subjects after search. These suggestions never determine an answer."""
import argparse
import json
import re
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import ImageColor

from grounding import DETECTOR, WEIGHTS, Grounder, color_share, extract_subject, tagger
from main import read_queries
from retrieval import Index
from temporal import parse_order


def describe(text, pos):
    order = parse_order(text)
    target = (order.target if order else text).lower().strip(" .?!")
    subject = extract_subject(target, pos)
    caption = re.sub(r"^(?:find|show|locate|search for) (?:me )?(?:a |an |the )?", "", target)
    caption = re.sub(r"\b(?:someone|somebody)\b", "person", caption)
    # For groups the members are more informative than a box around the scene.
    group = re.search(r"\b(?:rows?|groups?|clusters?|piles?|stacks?) of (\w+)\b", caption)
    # Preserve a parsed compound such as "folding chairs" when it follows "of".
    noun = subject.noun
    if group and not caption[group.start(1):].startswith(noun):
        noun = group[1]
    # A color immediately after an apparel cue can disambiguate person boxes.
    garment = re.search(r"\b(?:in|wearing) (?:a |an |the )?(?:(?:bright|dark|light) )?(\w+)", caption)
    shade = garment[1] if garment and garment[1] in ImageColor.colormap else None
    return caption, noun, bool(group), shade, subject.colors


def coverage(a, b):
    """Fraction of the smaller box covered by the larger one."""
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    def area(box):
        return (box[2]-box[0])*(box[3]-box[1])
    return w*h / max(1, min(area(a), area(b)))


def detect(detector, image, caption):
    """Grounding DINO assigns separate scores to each token of the whole caption."""
    import torch

    inputs = detector.processor(images=image, text=caption+".", return_tensors="pt",
                                images_kwargs={"do_resize": False}).to(detector.device)
    with torch.inference_mode():
        output = detector.model(**inputs)
        probs = output.logits[0].sigmoid().cpu().numpy()
        center, size = np.split(output.pred_boxes[0].cpu().numpy(), 2, axis=1)
    boxes = np.concatenate((center-size/2, center+size/2), axis=1).clip(0, 1)
    boxes = np.rint(boxes * np.array([*image.size, *image.size])).astype(int)
    ids = inputs.input_ids[0].tolist()

    def proposals(phrase):
        # Multiword nouns and words split into subword tokens need one joint score.
        tokens = detector.processor.tokenizer(phrase, add_special_tokens=False).input_ids
        if not tokens:
            return []
        start = next((i for i in range(len(ids)) if ids[i:i+len(tokens)] == tokens), None)
        if start is None or start + len(tokens) > probs.shape[1]:
            return []
        scores = probs[:, start:start+len(tokens)].mean(axis=1)
        return [(boxes[i].tolist(), float(scores[i])) for i in np.argsort(-scores)[:20]
                if scores[i] >= .2 and (boxes[i, 2:] > boxes[i, :2]).all()]

    return proposals


def select(image, proposals, noun, group=False, shade=None, colors=()):
    candidates = proposals(noun)
    clothes = proposals(shade) if shade else []

    def priority(pair):
        box, score = pair
        # Favor proposals enclosing the named garment, or containing the named hue.
        if clothes:
            match = max((s for b, s in clothes if coverage(box, b) >= .7
                         and b[1] >= box[1] and b[3] <= box[3]), default=0)
            score += .5 * match
        if colors:
            score += .1 * min(1., color_share(image.crop(box), colors) / .1)
        return score

    chosen = []
    for box, score in sorted(candidates, key=priority, reverse=True):
        if chosen and (not group or score < .5*chosen[0]["score"]):
            break
        if any(coverage(box, old["box"]) > .7 for old in chosen):
            continue
        chosen.append({"box": box, "score": round(score, 5)})
    return chosen


def locate(image, text, pos, detector):
    caption, noun, group, shade, colors = describe(text, pos)
    proposals = detect(detector, image, caption)
    boxes = select(image, proposals, noun, group, shade, colors)
    kind = "subject"
    if not boxes:
        # An abstract event can have no physical box. Name a visible contextual
        # noun explicitly so the reader never mistakes it for a verified event.
        kind = "context"
        tagged = pos.tag(re.findall(r"[a-z-]+", caption))
        for is_noun, terms in groupby(tagged, key=lambda item: item[1].startswith("NN")):
            if not is_noun:
                continue
            group_name = " ".join(w for w, _ in terms if w not in ImageColor.colormap)
            if not group_name or group_name in noun:
                continue
            options = select(image, proposals, group_name)
            if options and options[0]["score"] >= .35:
                noun, boxes = group_name, options
                break
    return {"kind": kind if boxes else "unlocated", "label": noun, "size": image.size,
            "boxes": boxes, "caption": caption}


def run(index, queries, answers, pos, detector):
    by_stamp = {(str(v), round(float(t), 6)): i for i, (v, t) in enumerate(zip(index.ids, index.times))}
    output = []
    for q, a in zip(queries, answers, strict=True):
        if a["id"] != q["id"]:
            raise ValueError("Answers must match the input order")
        if a["status"] == "NOT_FOUND":
            location = dict(kind="absent", boxes=[])
        else:
            row = by_stamp[a["video_id"], a["time_s"]]
            location = locate(index.preview(row), q["text"], pos, detector)
        output.append({"query": q, "answer": a, **location})
    return {"model": DETECTOR, "revision": WEIGHTS, "locations": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=Path("queries.json"))
    parser.add_argument("--answers", type=Path, default=Path("answers.json"))
    parser.add_argument("--out", type=Path, default=Path("results/stage4/locations.json"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    result = run(Index.load(args.index), read_queries(args.queries),
                 json.loads(args.answers.read_text()), tagger(), Grounder(args.device))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+"\n")
