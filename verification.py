"""Verify a ranked shortlist using only query text, saved embeddings and previews."""
from dataclasses import asdict, dataclass

import numpy as np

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


def decide(candidate, colored, rule=Rule()):
    if not candidate["neighbor_supported"]:
        return "isolated action"
    if not colored and candidate["gap"] <= rule.strong_gap:
        return "pass"
    weak = candidate["gap"] > rule.max_gap
    floor = rule.strong_box if weak else rule.box_floor
    boxes = [b for b in candidate["boxes"] if b["confidence"] >= floor]
    if not boxes:
        return "weak subject match" if weak else "weak detection"
    if colored and max(b["color_share"] for b in boxes) < rule.color_floor:
        return "color mismatch"
    return "pass"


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
    def __init__(self, device):
        self.tagger = tagger()
        self.detector = Grounder(device)

    def search(self, index, q, encoder, trace=None, exhaustive=False):
        curve, target = rank(index, q["text"], encoder, q["id"], trace)
        subject = extract_subject(target, self.tagger)
        gaps = subject_gaps(index, encoder.text(f"a photo of a {subject.noun}."))
        rows = np.flatnonzero(np.isfinite(curve))
        scores = curve[rows]
        top = rows[np.argsort(-scores, kind="stable")[:5]]
        peak = float(scores.max()) if len(rows) else None
        z = float((peak - scores.mean()) / scores.std()) if len(rows) and scores.std() else 0.
        record = dict(id=q["id"], subject=asdict(subject), peak=peak, z=z, candidates=[])
        result = {"id": q["id"], "status": "NOT_FOUND"}
        for row in top:
            answer = index.answer(q["id"], row, curve[row])
            candidate = dict(video=answer["video_id"], time=answer["time_s"],
                             score=answer["score"], gap=round(float(gaps[row]), 6),
                             neighbor_supported=not subject.action or supported(index, curve, row),
                             boxes=[])
            # Skip expensive box inference for clear decisions, unless collecting
            # complete evidence for an offline experiment.
            if exhaustive or decide(candidate, subject.colors) in {"weak detection", "weak subject match"}:
                candidate["boxes"] = self.detector.boxes(index.preview(row), subject)
            candidate["reason"] = decide(candidate, subject.colors)
            record["candidates"].append(candidate)
            if candidate["reason"] == "pass" and result["status"] == "NOT_FOUND":
                result = answer
                if not exhaustive:
                    break
        if trace is not None:
            trace.append(record)
        return result
