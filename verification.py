"""Verify a ranked shortlist using only query text, saved embeddings and previews."""
from dataclasses import asdict, dataclass

import numpy as np
from PIL import ImageOps

from competition import LabelBank
from grounding import Grounder, extract_subject, object_required, tagger
from interactions import (
    InteractionReview,
    check_depiction,
    depiction,
    parse_interaction,
)
from regions import view_prompts
from relations import Evidence, plan_for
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
    refine: bool = False
    require_object: bool = False
    min_margin: float | None = None


FAST = Rule()
PARSED = Rule(refine=True)
OBJECTS = Rule(refine=True, require_object=True)
SAFE = Rule(refine=True, require_object=True, min_margin=.01)
ORIGINAL = Rule(min_prominence=None, reject_gap=None, box_budget=5, preview_edge=768)


def route(candidate, colored, rule):
    """Decide whether the candidate needs pixel evidence."""
    if not candidate["neighbor_supported"]:
        return "isolated action"
    gap = candidate["gap"]
    if rule.reject_gap is not None and gap > rule.reject_gap:
        return "subject too far from peak"
    if rule.require_object and candidate.get("object_required", True):
        return "verify"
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
    if (rule.min_margin is not None and not colored and candidate.get("object_required")
            and boxes[0]["confidence"] < rule.strong_box):
        if boxes[0]["competition"]["margin"] < rule.min_margin:
            return "ambiguous label"
    return "pass"


def shortlist(candidates, colors, rule, detect, exhaustive=False):
    """Use the same control flow for live search and offline evidence replay.

    Only actual requests for verification spend the budget. Cheap decisions
    remain available across the shortlist. Extra diagnostic boxes never vote.
    """
    records = []
    winner = None
    # Spend limited box calls on candidates within the ordinary gap first.
    # Preserve the rank order and the returned score of each passing result.
    pending = [i for i, c in enumerate(candidates) if route(c, colors, rule) == "verify"]
    if rule.require_object:
        pending.sort(key=lambda i: candidates[i]["gap"] > rule.max_gap)
    budget = set(pending[:rule.box_budget])
    for i, item in enumerate(candidates):
        c = dict(item, boxes=[])
        reason = route(c, colors, rule)
        if reason == "verify" and i not in budget:
            reason = "outside verification budget"
        c["checked"] = reason == "verify"
        if c["checked"] or exhaustive:
            c["boxes"] = detect(i)
        if c["checked"]:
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


def credible_interval(ids, allowed, target):
    """For a distinctive peak, require at least half its rise above the clip median."""
    valid = np.isfinite(allowed)
    if not valid.any():
        return False
    in_clip = ids == ids[np.argmax(np.where(valid, allowed, -np.inf))]
    clip = target[in_clip]
    floor = np.median(clip)
    peak = clip.max() - floor
    return peak < 0.02 or target[in_clip & valid].max() - floor >= peak / 2


class Verifier:
    rule = SAFE
    bank = None
    relations = False
    interactions = False

    def __init__(self, device, rule=SAFE, *, relations=True, interactions=True):
        self.relations = relations
        self.interactions = interactions and relations
        self.rule = rule
        self.tagger = tagger()
        self.detector = Grounder(device)

    def search(self, index, q, encoder, trace=None, exhaustive=False):
        if self.relations and self.rule == SAFE and not exhaustive:
            plan = plan_for(q["text"])
            if plan:
                review = Evidence(index, self.detector, self.rule.preview_edge, plan, q["text"])
                return review.search(encoder, q["id"], trace)
        curve, target = rank(index, q["text"], encoder, q["id"], trace)
        subject = extract_subject(target, self.tagger, refine=self.rule.refine)
        concrete = self.rule.require_object and object_required(subject)
        concept = encoder.text(f"a photo of a {subject.noun}.")
        gaps = subject_gaps(index, concept)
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
                gap=round(float(gaps[row]), 6), object_required=concrete,
                prominence=float((curve[row]-mean)/std) if std else 0.,
                neighbor_supported=not subject.action or supported(index, curve, row),
            ))

        def detect(i):
            image = index.preview(top[i])
            edge = self.rule.preview_edge
            if max(image.size) > edge:
                image = ImageOps.contain(image, (edge, edge))
            boxes = self.detector.boxes(image, subject)
            # Color already supplies an independent pixel check. For an
            # ambiguous uncolored subject use the highest-confidence box.
            if (concrete and not subject.colors and self.rule.min_margin is not None
                    and boxes and self.rule.box_floor <= boxes[0]["confidence"] < self.rule.strong_box
                    and candidates[i]["gap"] <= self.rule.max_gap):
                if self.bank is None or self.bank.encoder is not encoder:
                    self.bank = LabelBank(encoder)
                best = boxes[0]
                best["competition"] = self.bank.compare(image, best["box"], subject.noun, concept)
            return boxes

        extra = self.interactions and self.rule == SAFE and not exhaustive
        if extra and len(top):
            art = depiction(target)
            order = parse_order(q["text"])
            if art and order is None:
                return check_depiction(index, curve, art, encoder, self.detector, q["id"], trace)
            # A temporal filter can leave only background. Never promote that
            # weak remnant if the target has a distinct peak outside the window.
            if order:
                full = index.vectors @ encoder.text(target)
                if not credible_interval(index.ids, curve, full):
                    if trace is not None:
                        trace.append(dict(id=q["id"], subject=asdict(subject), candidates=[],
                                          reason="target outside interval", detector_calls=0))
                    return {"id": q["id"], "status": "NOT_FOUND"}
        winner, records = shortlist(candidates, subject.colors, self.rule, detect, exhaustive)
        if trace is not None:
            trace.append(dict(id=q["id"], subject=asdict(subject), peak=peak,
                              z=candidates[0]["prominence"] if candidates else 0.,
                              candidates=records,
                              detector_calls=len(records) if exhaustive else
                              sum(c["checked"] for c in records)))
        if extra and len(top):
            spec = parse_interaction(q["text"])
            if spec:
                # A person role or compound object can fail the first noun
                # check. Only use its top clip as a proposal. Require direct
                # evidence for the complete relation before accepting a frame.
                row = top[0 if winner is None else winner]
                base = index.answer(q["id"], row, curve[row])
                record = trace[-1] if trace is not None else None
                if record is not None:
                    record["initial_verified"] = winner is not None
                review = InteractionReview(index, self.detector, self.rule.preview_edge, q["text"], spec)
                return review.refine(base, encoder, self.tagger, record)
        if winner is None:
            return {"id": q["id"], "status": "NOT_FOUND"}
        row = top[winner]
        return index.answer(q["id"], row, curve[row])
