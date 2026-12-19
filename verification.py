"""Verify a ranked shortlist using only query text, saved embeddings and previews."""
from dataclasses import asdict, dataclass

import numpy as np
from PIL import ImageOps

from grounding import Grounder, extract_subject, tagger
from regions import view_prompts
from temporal import ordered_best, parse_order


@dataclass(frozen=True)
class Rule:
    strong_gap: float = .02
    max_gap: float = .04
    box_floor: float = .15
    strong_box: float = .60
    color_floor: float = .05
    min_prominence: float | None = 1.75
    reject_gap: float | None = .06
    box_budget: int = 2
    preview_edge: int = 512


ORIGINAL = Rule(min_prominence=None, reject_gap=None, box_budget=5, preview_edge=768)


def route(candidate, colored, rule):
    """Decide whether the candidate needs pixel evidence."""
    if not candidate["neighbor_supported"]:
        return "isolated action"
    gap = candidate["gap"]
    if rule.reject_gap is not None and gap > rule.reject_gap:
        return "subject too far from peak"
    prominent = (rule.min_prominence is not None and
                 candidate.get("prominence", 0.) >= rule.min_prominence)
    if not colored and (gap <= rule.strong_gap or (gap <= rule.max_gap and prominent)):
        return "pass"
    return "verify"


def decide(candidate, colored, rule=ORIGINAL):
    reason = route(candidate, colored, rule)
    if reason != "verify":
        return reason
    weak = candidate["gap"] > rule.max_gap
    floor = rule.strong_box if weak else rule.box_floor
    boxes = [b for b in candidate["boxes"] if b["confidence"] >= floor]
    if not boxes:
        return "weak subject match" if weak else "weak detection"
    if colored and max(b["color_share"] for b in boxes) < rule.color_floor:
        return "color mismatch"
    return "pass"


def shortlist(candidates, colors, rule, detect, exhaustive=False):
    """Use the same control flow for live search and offline evidence replay.

    Only actual requests for verification spend the budget. Cheap decisions
    remain available across the shortlist. Extra diagnostic boxes never vote.
    """
    records = []
    winner = None
    calls = 0
    for i, item in enumerate(candidates):
        c = dict(item, boxes=[])
        reason = route(c, colors, rule)
        if reason == "verify" and calls >= rule.box_budget:
            reason = "verification budget reached"
        c["checked"] = reason == "verify"
        if c["checked"] or exhaustive:
            c["boxes"] = detect(i)
        if c["checked"]:
            calls += 1
            reason = decide(c, colors, rule)
        c["reason"] = reason
        records.append(c)
        if reason == "pass" and winner is None:
            winner = i
            if not exhaustive:
                break
    return winner, records


def supported(index, curve, row):
    # Do not borrow support across videos, sampling gaps or temporal boundaries.
    local = (index.ids == index.ids[row]) & np.isfinite(curve)
    near = local & (np.abs(index.times - index.times[row]) <= 1.0)
    near[row] = False
    if not near.any():
        return True  # Insufficient context to contradict a short event.
    return bool(curve[near].max() >= np.median(curve[local]))


def subject_gaps(index, concept):
    """Distance below the archive peak on an independent subject-only prompt."""
    cosine = index.vectors @ concept
    if index.tiles is not None:
        cosine = np.maximum(cosine, (index.tiles @ concept).max(axis=1))
    return cosine.max() - cosine


def rank(index, text, encoder, query_id, trace):
    order = parse_order(text)
    if order:
        curve = ordered_best(index, query_id, order, encoder, trace, return_curve=True)
        return curve, order.target
    if index.boxes is not None:
        scene, detail = view_prompts(text)
        return index.scores(encoder.text(scene), encoder.text(detail)), text
    return index.scores(encoder.text(text)), text


class Verifier:
    rule = Rule()

    def __init__(self, device, rule=Rule()):
        self.rule = rule
        self.tagger = tagger()
        self.detector = Grounder(device)

    def search(self, index, q, encoder, trace=None, exhaustive=False):
        curve, target = rank(index, q["text"], encoder, q["id"], trace)
        subject = extract_subject(target, self.tagger)
        gaps = subject_gaps(index, encoder.text(f"a photo of a {subject.noun}."))
        rows = np.flatnonzero(np.isfinite(curve))
        scores = curve[rows]
        top = rows[np.argsort(-scores, kind="stable")[:5]]
        mean, std = (scores.mean(), scores.std()) if len(scores) else (0., 0.)
        peak = float(scores.max()) if len(rows) else None
        candidates = []
        for row in top:
            a = index.answer(q["id"], row, curve[row])
            candidates.append(dict(
                video=a["video_id"], time=a["time_s"], score=a["score"],
                gap=round(float(gaps[row]), 6),
                prominence=float((curve[row]-mean)/std) if std else 0.,
                neighbor_supported=not subject.action or supported(index, curve, row),
            ))

        def detect(i):
            image = index.preview(top[i])
            edge = self.rule.preview_edge
            if max(image.size) > edge:
                image = ImageOps.contain(image, (edge, edge))
            return self.detector.boxes(image, subject)

        winner, records = shortlist(candidates, subject.colors, self.rule, detect, exhaustive)
        if trace is not None:
            trace.append(dict(id=q["id"], subject=asdict(subject), peak=peak,
                              z=candidates[0]["prominence"] if candidates else 0.,
                              candidates=records,
                              detector_calls=len(records) if exhaustive else
                              sum(c["checked"] for c in records)))
        if winner is None:
            return {"id": q["id"], "status": "NOT_FOUND"}
        row = top[winner]
        return index.answer(q["id"], row, curve[row])
