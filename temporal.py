"""Estimate event intervals from the stored CLIP vectors. No frames or labels needed."""
import re
from dataclasses import dataclass

import numpy as np

# Treat short dips as possible occlusions, then wait for a sustained drop on exits.
GAP_SECONDS = 3.0
MIN_RISE = 0.01
PEAK_FRACTION = 0.20


@dataclass(frozen=True)
class Order:
    target: str
    relation: str
    references: tuple[str, ...]
    departure: bool


# Make a positive visual prompt from a clause describing an object's disappearance.
_EXIT = re.compile(
    r"\s+(?:(?:is|are|was|were|has|have|had)\s+)?(?:both\s+|all\s+)?"
    r"(?:gone|left|leaves?|disappears?|disappeared|exits?|exited|out of (?:view|frame))"
    r"(?:\s+(?:the )?(?:scene|frame|view|foreground))?$", re.I)
_CROSSING = re.compile(r"\s+(?:passes|pass|passed|appears?|appeared|crosses|cross|crossed)$", re.I)


def parse_order(text):
    parts = re.split(r"\b(before|after|once)\b", text.strip(), maxsplit=1, flags=re.I)
    if len(parts) != 3:
        return None
    target, relation, context = parts
    if not target:
        context, _, target = context.partition(",")
    context = context.strip(" ,.!?")
    target = target.strip(" ,")
    if not target or not context:
        return None
    refs = []
    departure = False
    for phrase in re.split(r"\s+and\s+|,\s*(?:and\s+)?", context, flags=re.I):
        departure |= bool(_EXIT.search(phrase))
        phrase = _CROSSING.sub("", _EXIT.sub("", phrase))
        phrase = re.sub(r"^(?:(?:the|a|an|both)\s+)+", "", phrase.strip(), flags=re.I)
        if phrase:
            refs.append(phrase)
    if not refs:
        return None
    return Order(target, "before" if relation.lower() == "before" else "after",
                 tuple(refs), departure)


def smooth(times, scores, fps):
    # A triangular kernel reaches zero at +/- 1 s. Split on missing samples.
    weights = np.convolve(np.ones(fps), np.ones(fps)) / fps**2
    smoothed = np.empty(len(scores))
    for group in np.split(np.arange(len(scores)), np.flatnonzero(np.diff(times) > 2 / fps) + 1):
        padded = np.pad(scores[group], fps - 1, mode="edge")
        smoothed[group] = np.convolve(padded, weights, mode="valid")
    return smoothed


def episode(times, scores, fps):
    """Locate the strongest sustained peak relative to the clip's own background."""
    smoothed = smooth(times, scores, fps)
    peak = int(smoothed.argmax())
    base = np.percentile(smoothed, 20)
    rise = smoothed[peak] - base
    if rise < MIN_RISE:
        return None
    strong = np.flatnonzero(smoothed >= base + PEAK_FRACTION * rise)
    # Bridge short interruptions while keeping separate appearances distinct.
    splits = np.flatnonzero(np.diff(times[strong]) > GAP_SECONDS) + 1
    event = next(g for g in np.split(strong, splits) if peak in g)
    return dict(start_s=float(times[event[0]]), peak_s=float(times[peak]),
                end_s=float(times[event[-1]]), peak_score=float(smoothed[peak]))


def ordered_best(index, query_id, order, encoder, trace=None, *, return_curve=False):
    target = index.vectors @ encoder.text(order.target)
    curves = [index.vectors @ encoder.text(ref) for ref in order.references]
    best = None
    # All events in a comparison must belong to one video.
    for video in np.unique(index.ids):
        rows = np.flatnonzero(index.ids == video)
        times = index.times[rows]
        events = [episode(times, curve[rows], index.fps) for curve in curves]
        if any(e is None for e in events):
            continue
        if order.relation == "before":
            boundary = min(e["start_s"] for e in events)
            valid = times < boundary
        else:
            boundary = max(e["end_s"] for e in events)
            valid = times > boundary
            if order.departure:
                valid &= times >= boundary + GAP_SECONDS
        allowed = rows[valid]
        if not len(allowed):
            continue
        row = int(allowed[target[allowed].argmax()])
        # The target determines the frame. Reference strength also informs clip selection.
        score = 0.75 * float(target[row]) + 0.25 * np.mean([e["peak_score"] for e in events])
        if best is None or score > best[0]:
            best = (score, row, events, allowed)

    if best is None:
        # Stage 1 needs a frame even when no ordered interval can be established.
        row = int(target.argmax())
        score = float(target[row])
        events, allowed = [], []
    else:
        score, row, events, allowed = best
    if trace is not None:
        trace.append(dict(id=query_id, target=order.target, relation=order.relation,
                          references=list(order.references), video_id=str(index.ids[row]),
                          events=events, fallback=best is None,
                          eligible_s=([float(index.times[allowed[0]]), float(index.times[allowed[-1]])]
                                      if len(allowed) else []),
                          chosen_s=float(index.times[row]), target_score=float(target[row])))
    if return_curve:
        # Reuse the exact Stage 1 gate. Keep alternatives in the selected clip.
        curve = np.full(len(target), -np.inf)
        if best is not None:
            curve[allowed] = .75 * target[allowed].astype(float) + .25 * np.mean(
                [e["peak_score"] for e in events])
        return curve
    return index.answer(query_id, row, score)
