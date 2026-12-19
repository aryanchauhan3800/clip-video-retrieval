"""Verify interactions in a candidate clip and depicted subjects in local image crops.

The shortlist comes from the text and stored frames. All times come from the index.
"""

import re
from dataclasses import dataclass
from itertools import product

import numpy as np
from PIL import Image, ImageOps

from grounding import lexicon
from regions import view_prompts
from relations import (
    Evidence,
    Plan,
    cx,
    diverse_rows,
    height,
    hue_ok,
    match,
    top_spaced,
    width,
)
from temporal import parse_order


@dataclass(frozen=True)
class Interaction:
    kind: str
    anchor: str
    item: str = ""
    description: str = ""
    support: str = ""


def parse_interaction(text):
    """Recognize placement, reach and exchange phrases with a named surface."""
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
    reaching = re.search(r"\breach(?:ing|es|ed)? (?:onto|over|across)\s+", t)
    if surface:
        desc = re.split(r"\b(?:is|was|has been)\b", t[: surface.start()])[0].strip()
        if not desc or re.search(r"\b(?:person|people|someone|man|woman|child)\b", desc):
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
    elif reaching:
        desc = t[: reaching.start()].strip()
        anchor = t[reaching.end() :]
        kind = "reach"
    else:
        return None
    anchor = re.sub(r"^(?:an?|the) +", "", anchor)
    anchor = re.split(
        r"[,.;!?]|\s+(?:as|at|while|between|in|on|with|beside|to|from|near|by|and|where|inside|outside)\b",
        anchor,
    )[0].strip()
    if not anchor or not anchor.split()[-1].isalpha():
        return None
    return Interaction(kind, anchor.split()[-1], desc.split()[-1] if desc else "", desc, anchor)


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


def plural_item(word):
    """A conservative suffix check for regular English plurals."""
    return word.endswith("s") and not word.endswith(("ss", "us", "is"))


class InteractionReview(Evidence):
    def __init__(self, index, detector, edge, query, spec):
        plan = (
            Plan("support", spec.item, spec.anchor, item="person")
            if spec.kind == "support"
            else Plan("exchange", "person", spec.anchor, item="hand")
        )
        # Plural compounds can describe an entire group on a surface.
        if spec.kind == "support" and plural_item(spec.item) and spec.description:
            plan = Plan("support", spec.description, spec.anchor, item="person")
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
            groups[self.plan.actor], groups[self.spec.anchor]
        ):
            if (
                min(score, base) < 0.25
                or not (
                    supported_by(item, seat)
                    or (
                        plural_item(self.spec.item)
                        and seat[0] <= item[0] < item[2] <= seat[2]
                        and seat[1] <= item[1] < item[3] <= seat[3]
                        and height(item) < height(seat) / 2
                    )
                )
                or not hue_ok(image, item, self.spec.description)
                or not hue_ok(image, seat, self.spec.support)
            ):
                continue
            # A resting object should persist at the same position on both sides.
            patch = np.asarray(image.crop(item), dtype=np.float32)
            diffs = []
            for j in neighbors:
                near = self.index.preview(j).resize(image.size)
                diffs.append(float(abs(patch - np.asarray(near.crop(item))).mean() / 255))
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
        anchor_feature = None
        for proposal, vector, scores in zip(proposals, vectors, vectors @ prompts.T, strict=True):
            row, item, surface, confidence, base, diffs = proposal
            similarity = scores[0]
            if not detailed and min(confidence, base) < 0.35:
                # Weak proposals with no attribute to corroborate them need a
                # second cue. Compare the object against its surrounding support.
                if anchor_feature is None:
                    anchor_feature = encoder.text(f"a photo of a {self.spec.anchor}.")
                if similarity <= float(vector @ anchor_feature):
                    continue
            if detailed and similarity <= scores[1]:
                continue
            quality = float(np.sqrt(confidence * base) * similarity * (1 - max(diffs)))
            if quality <= winners.get(row, {}).get("quality", 0):
                continue
            winners[row] = {
                "checked_times_s": [float(self.index.times[j]) for j in self.neighbors(row)],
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
            anchor[0] <= cx(b) <= anchor[2] and abs(cy(b) - anchor[1]) < height(anchor) * 0.5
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

            if not self.worn_item(row, [mark_local(b, "participant")["box"] for b in pair]):
                continue
            return {
                "checked_times_s": [
                    float(self.index.times[j]) for j in (neighbors[0], row, neighbors[1])
                ],
                "relative_gaps": [round(d / scale, 4) for d in (gaps[0], gap, gaps[1])],
                "evidence": [
                    mark_local(hand, "target"),
                    self.mark(row, anchor, "reference"),
                    *(mark_local(person, "participant") for person in pair),
                ],
            }

    def activity(self, rows, scores):
        """Sample peaks in local change near a detected surface in a fixed view."""
        idx = self.index
        anchors = []
        for i in rows[:2]:
            boxes = self.boxes(i, self.spec.anchor)
            if boxes:
                anchors.append(boxes[0])
        if not anchors:
            return []
        if len(anchors) > 1 and abs(cx(anchors[0]) - cx(anchors[1])) > width(anchors[0]) / 2:
            return []
        x, y, r, _ = anchors[0]
        w = r - x
        size = self.get(rows[0])[0].size
        # Decode just the stored previews in this clip. Bound work on long clips.
        candidates = np.flatnonzero(np.isfinite(scores) & (idx.ids == idx.ids[rows[0]]))
        if len(candidates) > 256:
            candidates = np.sort(candidates[np.argsort(-scores[candidates], kind="stable")[:256]])
        if len(candidates) < 3 or w < 4:
            return []
        regions = []
        for j in candidates:
            image = idx.preview(j).convert("L").resize(size, resample=Image.Resampling.BICUBIC)
            regions.append(np.asarray(image.crop((x, y - w // 4, r, y + w // 4)), dtype=np.float32))
        changes = np.abs(np.diff(np.stack(regions), axis=0))
        gaps = np.diff(idx.times[candidates])
        mask = (gaps > 0) & (gaps <= 1.5 / idx.fps)
        transient = np.minimum(changes[:-1], changes[1:])
        spans = (
            [transient[:, :, w // 4 : 3 * w // 4]]
            if self.spec.kind == "exchange"
            else [transient[:, :, : w // 4], transient[:, :, -w // 4 :]]
        )
        adjacent = mask[1:] & mask[:-1]
        if not adjacent.any():
            return []
        curves = []
        for region in spans:
            curve = np.full(len(idx.ids), -np.inf)
            vals = region.mean(axis=(1, 2))
            ok = adjacent & (vals > np.median(vals[adjacent]))
            curve[candidates[1:-1][ok]] = vals[ok]
            curves.append(curve)
        return curves

    def worn_item(self, row, participants):
        """Check an explicit wearable on a participant instead of in the scene."""
        match = re.search(r"\bwear(?:s|ing)\s+(?:an? |the )?([a-z -]+)", self.text.lower())
        if not match:
            return True
        name = re.split(r"\s+(?:at|near|while|by|and|over|across|in|with|is|as)\b", match[1])[
            0
        ].strip()
        if not name:
            return True
        im = self.index.preview(row)
        self.calls += 1
        groups = self.detector.proposals(im, (name, "person"))
        return any(
            score >= 0.3
            and hue_ok(im, box, name)
            and any(a[0] <= cx(box) <= a[2] and a[1] <= cy(box) <= a[3] for a in participants)
            for box, score in groups[name]
        )

    def reach(self, row):
        """Associate a hand over the surface with the edge of a clothed actor."""
        image, _ = self.get(row)
        earlier = self.offset(row, -max(0.5, 1 / self.index.fps))
        if earlier is None:
            return
        for surface in self.boxes(row, self.spec.anchor)[:1]:
            if not hue_ok(image, surface, self.spec.support):
                continue
            for hand in self.boxes(row, "hand", 0.2):
                if not surface[0] <= cx(hand) <= surface[2] or abs(
                    cy(hand) - surface[1]
                ) > 0.25 * width(surface):
                    continue
                for actor in self.boxes(row, "person", 0.35):
                    h = height(actor)
                    side = 1 if cx(actor) > cx(surface) else -1
                    if (
                        side * (cx(actor) - cx(hand)) < 0.10 * h
                        or abs(cx(hand) - actor[0 if side > 0 else 2]) > 0.13 * h
                        or not 0.22 * h < cy(hand) - actor[1] < 0.75 * h
                        or not hue_ok(image, actor, self.spec.description, True)
                    ):
                        continue
                    previous = match(actor, self.boxes(earlier, "person", 0.35), moving=True)
                    if previous is None:
                        continue
                    # Exclude stationary hands and carried objects.
                    current = np.asarray(image.crop(hand), dtype=np.float32)
                    past = np.asarray(self.get(earlier)[0].crop(hand), dtype=np.float32)
                    delta = float(abs(current - past).mean() / 255.0)
                    if delta < 0.04:
                        continue
                    return dict(
                        checked_times_s=[float(self.index.times[j]) for j in (earlier, row)],
                        change=delta,
                        evidence=[
                            self.mark(row, hand, "target"),
                            self.mark(row, actor, "participant"),
                            self.mark(row, surface, "reference"),
                        ],
                    )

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
            activity = self.activity(rows, scores)
            rows = diverse_rows(self.index, [*activity, scores], count=8, gap=1)
            for i in rows:
                found = self.meeting(i) if self.spec.kind == "exchange" else self.reach(i)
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
            if i == selected and self.spec.kind != "support":
                break
        if record is not None:
            record["interaction"] = {
                "kind": self.spec.kind,
                "neutral": neutral,
                "initial": base,
                "candidates": checks,
                "selected_s": float(self.index.times[selected]) if selected is not None else None,
            }
            record["detector_calls"] += self.calls
        if selected is None:
            return {"id": base["id"], "status": "NOT_FOUND"}
        return self.index.answer(base["id"], selected, scores[selected])


def depiction(text):
    """Extract the subject depicted in an explicitly named illustration."""
    m = re.search(
        r"\b(picture|painting|drawing|illustration|poster|photo|photograph|portrait|image|mural|diagram)\s+of\s+(?:an? |the )?(.+)",
        text.lower(),
    )
    if not m:
        return None
    subject = re.split(
        r"[,.;!?]|\s+(?:hanging|mounted|on|in|near|by|beside|along|above|below|at|next|against)\b",
        m[2],
    )[0].strip()
    return (m[1], subject) if subject else None


def agrees(a, b):
    """Require at least half the union of two regions to overlap."""
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = width(a) * height(a) + width(b) * height(b) - dx * dy
    return union > 0 and dx * dy >= 0.5 * union


def check_depiction(index, scores, art, encoder, detector, identifier, trace):
    """Ground the medium first, then compare the content of its candidate regions."""
    medium, subject = art
    media = tuple(dict.fromkeys([medium, "wall art", "poster", "painting", "sign"]))
    labels = tuple(dict.fromkeys([*media, subject]))
    prompts = [
        f"a {medium} of {subject}",
        f"a {medium}",
        f"a photo of a {medium} of {subject}.",
        f"a photo of a {medium}.",
    ]
    text = encoder.texts(prompts)
    seen, candidates = set(), []
    best = None
    for i in np.argsort(-scores, kind="stable"):
        clip = str(index.ids[i])
        if clip in seen or not np.isfinite(scores[i]):
            continue
        seen.add(clip)
        image = index.preview(i)
        groups = detector.proposals(image, labels)
        # Reject slivers, whole walls and regions clipped at the image edge.
        proposals = []
        for name in media:
            for box, confidence in groups[name][:3]:
                left, top, right, bottom = box
                if (
                    confidence >= 0.2
                    and min(left, top, image.width - right, image.height - bottom) > 0
                    and min(width(box), height(box)) >= 8
                    and width(box) * height(box) < image.width * image.height / 2
                ):
                    proposals.append((name, box))
        # A single ambiguous label (such as a sign) is weak evidence for art.
        boxes = list(
            dict.fromkeys(
                box
                for name, box in proposals
                if any(other != name and agrees(box, b) for other, b in proposals)
            )
        )
        record = dict(
            video=clip,
            time=float(index.times[i]),
            score=float(scores[i]),
            reason="no content match",
            evidence=[],
        )
        candidates.append(record)
        if boxes:
            features = encoder.images([image.crop(b) for b in boxes])
            for box, sim in zip(boxes, features @ text.T, strict=True):
                margin = float(min(sim[0] - sim[1], sim[2] - sim[3]))
                if margin > 0.01 and margin > record.get("margin", 0):
                    record.update(
                        reason="supported",
                        margin=margin,
                        evidence=[
                            dict(time_s=record["time"], role="target", size=image.size, box=box)
                        ],
                    )
                    if best is None or margin > best[0]:
                        best = (margin, i)
        if len(seen) >= 3:
            break
    if trace is not None:
        trace.append(
            dict(
                id=identifier,
                operator="depiction",
                subject={"noun": subject},
                candidates=candidates,
                detector_calls=len(candidates),
            )
        )
    if best is None:
        return {"id": identifier, "status": "NOT_FOUND"}
    return index.answer(identifier, best[1], scores[best[1]])
