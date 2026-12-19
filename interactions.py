"""Contrast a request with its scene, then test for visual evidence in the same clip.

Uses only the live search result to restrict the video. All times are read from the index.
"""

import re
from dataclasses import dataclass
from itertools import product

import numpy as np
from PIL import ImageOps

from grounding import lexicon
from regions import view_prompts
from relations import Evidence, Plan, cx, height, hue_ok, top_spaced, width
from temporal import parse_order


@dataclass(frozen=True)
class Interaction:
    kind: str
    anchor: str
    item: str = ""
    description: str = ""
    support: str = ""


def parse_interaction(text):
    """Explicit surface placement or an exchange across a named surface."""
    if parse_order(text):
        return None
    t = re.sub(r"^(?:show|find|locate|see)(?: me)? +", "", text.strip().lower())
    t = re.sub(r"^(?:an?|the) +", "", t)
    surface = re.search(
        r"\b(?:rest(?:s|ing)?|lying|lies?|laid|placed|set|perched|sitting) (?:on(?: top of)?|atop)\s+",
        t,
    )
    handoff = re.search(
        r"\b(?:exchang(?:e|es|ed|ing)|hand[- ]?off|hand(?:ing|ed)|pass(?:ing|ed) (?:an?|the|their|some)|giv(?:ing|es?)|transfer(?:ring|red)?)\b",
        t,
    )
    if surface:
        desc = re.split(r"\b(?:is|was|has been)\b", t[: surface.start()])[0].strip()
        if not desc or re.search(
            r"\b(?:person|people|someone|man|woman|child)\b", desc
        ):
            return None
        anchor = t[surface.end() :]
        kind = "support"
    elif handoff:
        across = re.search(r"\b(?:across|over)\s+", t[handoff.end() :])
        if not across:
            return None
        anchor = t[handoff.end() + across.end() :]
        desc = ""
        kind = "exchange"
    else:
        return None
    anchor = re.sub(r"^(?:an?|the) +", "", anchor)
    anchor = re.split(
        r"[,.;!?]|\s+(?:as|at|while|between|in|on|with|beside|to|from|near|by|and|where|inside|outside)\b",
        anchor,
    )[0].strip()
    if not anchor or not anchor.split()[-1].isalpha():
        return None
    return Interaction(
        kind, anchor.split()[-1], desc.split()[-1] if desc else "", desc, anchor
    )


def scene_only(text, tagger):
    words = re.findall(
        r"[a-z]+(?:-[a-z]+)*", re.sub(r"^(find|show|locate)( me)? +", "", text.lower())
    )
    groups, group = [], []
    abstract = {
        "noun.act",
        "noun.phenomenon",
        "noun.event",
        "noun.state",
        "noun.process",
        "noun.relation",
    }
    for word, pos in tagger.tag(words) + [("", "END")]:
        if pos.startswith(("JJ", "NN", "DT")):
            group.append((word, pos))
            continue
        if group and group[-1][1].startswith("NN"):
            senses = lexicon().synsets(group[-1][0], pos="n")
            if not senses or senses[0].lexname() not in abstract:
                groups.append(" ".join(w for w, _ in group))
        group = []
    return ", ".join(groups[:-1]) + " and " + groups[-1] if len(groups) >= 2 else None


def contrast(index, text, neutral, encoder):
    # Retain the original similarity and add its margin over the scene.
    # Subtract *within* each view so that two different crops never compete.
    terms = list(view_prompts(text))
    if neutral:
        terms.extend(view_prompts(neutral))
    vec = encoder.texts(terms)
    full, detail = 2 * vec[:2] - vec[2:] if neutral else vec
    return index.scores(full, detail)


def supported_by(item, surface):
    coverage = max(0, min(item[2], surface[2]) - max(item[0], surface[0])) / width(item)
    return (
        coverage >= 0.8
        and width(item) < width(surface)
        and surface[1] - 0.2 * height(item) <= item[3] <= surface[3]
        and item[1] < surface[1] + 0.5 * height(surface)
    )


def cy(box):
    return (box[1] + box[3]) / 2


def facing(people, anchor):
    """Find similar-scale people on opposite sides at the height of the support."""
    for a, b in product(people, repeat=2):
        h = min(height(a), height(b))
        if (
            cx(a) < cx(anchor) < cx(b)
            and max(height(a), height(b)) <= 1.6 * h
            and abs(a[3] - b[3]) < 0.35 * h
            and cx(b) - cx(a) > 0.32 * h
            and a[2] >= anchor[0] - 0.4 * h
            and b[0] <= anchor[2] + 0.4 * h
            and max(a[1], b[1]) < anchor[1] < min(a[3], b[3])
        ):
            yield a, b


def contact(pair, hands, anchor):
    a, b = pair
    h = min(height(a), height(b))
    matches = []
    for hand in hands:
        x, y = cx(hand), cy(hand)
        if (
            cx(a) < x < cx(b)
            and anchor[0] <= x <= anchor[2]
            and abs(y - anchor[1]) <= 0.12 * h
            and max(abs(x - a[2]), abs(x - b[0])) <= 0.12 * h
            and max(width(hand), height(hand)) <= 0.25 * h
        ):
            # A bystander's hand can be the most confident detection. Prefer
            # the shared edge of the two participants at the top of the surface.
            distance = (x - a[2]) ** 2 + (x - b[0]) ** 2 + (y - anchor[1]) ** 2
            matches.append((distance, hand))
    return min(matches)[1] if matches else None


def separation(pair, others):
    """Measure the closest plausible gap with the same outer body edges and feet."""
    a, b = pair
    gaps = []
    for left, right in others:
        h = min(height(a), height(b))
        if (
            max(abs(left[0] - a[0]), abs(right[2] - b[2])) < 0.2 * h
            and max(abs(left[3] - a[3]), abs(right[3] - b[3])) < 0.2 * h
        ):
            gaps.append(right[0] - left[2])
    return min(gaps, default=None)


class InteractionReview(Evidence):
    def __init__(self, index, detector, edge, query, spec):
        plan = (
            Plan("support", spec.item, spec.anchor, item="person")
            if spec.kind == "support"
            else Plan("exchange", "person", spec.anchor, item="hand")
        )
        super().__init__(index, detector, edge, plan, query)
        self.spec = spec

    def neighbors(self, row):
        dt = max(1.0, 1 / self.index.fps)
        return self.offset(row, -dt), self.offset(row, dt)

    def placement(self, row):
        image, groups = self.get(row)
        neighbors = self.neighbors(row)
        if None in neighbors:
            return
        for (item, score), (seat, base) in product(
            groups[self.spec.item], groups[self.spec.anchor]
        ):
            if (
                min(score, base) < 0.25
                or not supported_by(item, seat)
                or not hue_ok(image, item, self.spec.description)
                or not hue_ok(image, seat, self.spec.support)
            ):
                continue
            # A resting object should persist at the same position on both sides.
            patch = np.asarray(image.crop(item), dtype=np.float32)
            diffs = []
            for j in neighbors:
                near = self.index.preview(j).resize(image.size)
                diffs.append(
                    float(abs(patch - np.asarray(near.crop(item))).mean() / 255)
                )
            if max(diffs) > 0.12:
                continue
            yield item, seat, score, base, diffs

    def supports(self, rows, encoder):
        proposals, patches = [], []
        for row in rows:
            for item, surface, confidence, base, diffs in self.placement(row):
                proposals.append((row, item, surface, confidence, base, diffs))
                patches.append(self.get(row)[0].crop(item))
        if not proposals:
            return {}
        # Contrast the requested attributes with the plain noun on the same
        # crop. No extra image encoding, category list or learned threshold.
        detailed = self.spec.description != self.spec.item
        captions = [self.spec.description] + ([self.spec.item] if detailed else [])
        prompts = encoder.texts([f"a photo of a {name}." for name in captions])
        vectors = np.concatenate(
            [encoder.images(patches[i : i + 16]) for i in range(0, len(patches), 16)]
        )
        winners = {}
        for proposal, scores in zip(proposals, vectors @ prompts.T, strict=True):
            row, item, surface, confidence, base, diffs = proposal
            similarity = scores[0]
            if detailed and similarity <= scores[1]:
                continue
            quality = float(np.sqrt(confidence * base) * similarity * (1 - max(diffs)))
            if quality <= winners.get(row, {}).get("quality", 0):
                continue
            winners[row] = {
                "checked_times_s": [
                    float(self.index.times[j]) for j in self.neighbors(row)
                ],
                "quality": quality,
                "appearance": float(similarity),
                "noun_only": float(scores[1]) if detailed else None,
                "mean_changes": diffs,
                "object_confidence": confidence,
                "support_confidence": base,
                "evidence": [
                    self.mark(row, item, "target"),
                    self.mark(row, surface, "support"),
                ],
            }
        return winners

    def zoom(self, row, bounds):
        patch = ImageOps.contain(self.index.preview(row).crop(bounds), (384, 384))
        groups = self.detector.proposals(patch, ("person", "hand"))
        self.calls += 1
        return (
            patch.size,
            [b for b, s in groups["person"] if s >= 0.35],
            [b for b, s in groups["hand"] if s >= 0.20],
        )

    def meeting(self, row):
        # Re-detect inside a larger view of the support and the people flanking it.
        anchors = self.boxes(row, self.spec.anchor, 0.3)
        if not anchors:
            return
        anchor = anchors[0]
        if not hue_ok(self.get(row)[0], anchor, self.spec.support):
            return
        hands = self.boxes(row, "hand", 0.20)
        if not any(
            anchor[0] <= cx(b) <= anchor[2]
            and abs(cy(b) - anchor[1]) < height(anchor) * 0.5
            for b in hands
        ):
            return
        if not any(facing(self.boxes(row, "person", 0.35), anchor)):
            return
        neighbors = self.neighbors(row)
        if None in neighbors:
            return
        x, y, r, b = anchor
        thumb = self.get(row)[0]
        src = self.index.preview(row)
        sx, sy = src.width / thumb.width, src.height / thumb.height
        bounds = (
            round((2 * x - r) * sx),
            round((2 * y - b) * sy),
            round((2 * r - x) * sx),
            round(b * sy),
        )
        size, people, local_hands = self.zoom(row, bounds)
        w, h = size
        support = (w / 3, h / 2, 2 * w / 3, h)
        comparisons = None
        for pair in facing(people, support):
            hand = contact(pair, local_hands, support)
            if not hand:
                continue
            if comparisons is None:
                comparisons = [self.zoom(j, bounds)[1] for j in neighbors]
            gaps = [separation(pair, facing(others, support)) for others in comparisons]
            scale = min(map(height, pair))
            gap = pair[1][0] - pair[0][2]
            if any(v is None or v - gap < 0.1 * scale for v in gaps):
                continue

            def mark_local(box, role):
                left, top, right, bottom = bounds
                coords = [
                    round(left + v * (right - left) / w)
                    if k % 2 == 0
                    else round(top + v * (bottom - top) / h)
                    for k, v in enumerate(box)
                ]
                return {
                    "time_s": float(self.index.times[row]),
                    "box": coords,
                    "size": src.size,
                    "role": role,
                }

            return {
                "checked_times_s": [
                    float(self.index.times[j])
                    for j in (neighbors[0], row, neighbors[1])
                ],
                "relative_gaps": [round(d / scale, 4) for d in (gaps[0], gap, gaps[1])],
                "evidence": [
                    mark_local(hand, "target"),
                    self.mark(row, anchor, "reference"),
                    *(mark_local(person, "participant") for person in pair),
                ],
            }

    def refine(self, base, encoder, tagger, record):
        neutral = scene_only(self.text, tagger)
        scores = contrast(self.index, self.text, neutral, encoder)
        scores[self.index.ids != base["video_id"]] = -np.inf
        rows = top_spaced(self.index, scores, count=8, gap=1.0)
        checks = []
        if self.spec.kind == "support":
            wins = self.supports(rows, encoder)
            selected = max(wins, key=lambda i: wins[i]["quality"], default=None)
        else:
            wins = {}
            selected = None
            for i in rows:
                found = self.meeting(i)
                if found:
                    selected = i
                    wins[i] = found
                    break
        for i in rows:
            checks.append(
                dict(
                    time=float(self.index.times[i]),
                    score=float(scores[i]),
                    **wins.get(i, {}),
                )
            )
            if i == selected and self.spec.kind == "exchange":
                break
        if record is not None:
            record["interaction"] = {
                "kind": self.spec.kind,
                "neutral": neutral,
                "initial": base,
                "candidates": checks,
                "selected_s": float(self.index.times[selected])
                if selected is not None
                else None,
            }
            record["detector_calls"] += self.calls
        if selected is None:
            return {"id": base["id"], "status": "NOT_FOUND"}
        return self.index.answer(base["id"], selected, scores[selected])
