"""Check explicit spatial predicates and short state changes on indexed previews.

The search plan depends on the text only. All positions are preview pixels.
A supported predicate with insufficient evidence abstains.
"""

import re
from dataclasses import dataclass

import numpy as np
from PIL import ImageColor, ImageOps

from grounding import color_share
from regions import view_prompts
from temporal import ordered_best, parse_order


@dataclass(frozen=True)
class Plan:
    kind: str
    actor: str = "person"
    anchor: str = ""
    direction: int = 0
    item: str = ""


def phrase(text):
    text = re.sub(r"^(?:find|show|locate|see)(?: me)? +", "", text.strip())
    text = re.sub(r"^(?:a|an|the|their|his|her) +", "", text)
    return re.split(
        r"[,.;!?]|\s+(?:wearing|standing|moving|walking|crossing|passing|"
        r"driving|running|riding|sitting|visible|in|on|beside|near|at|with|"
        r"along|by|across|through|to|from|is|was)\b",
        text,
    )[0].strip()


def plan_for(text):
    order = parse_order(text)
    target = (order.target if order else text).lower().strip()
    reference = " ".join(order.references).lower() if order else ""
    sign = {"left": -1, "right": 1}
    side = re.search(r"\b(left|right) of\b", target)
    front = re.search(r"\bin front of\b", target)
    if side or front:
        op = side or front
        anchor = phrase(target[op.end() :])
        actor = phrase(target[: op.start()])
        if re.search(r"\b(person|man|woman|pedestrian|someone|somebody|people|walker)\b", actor):
            actor = "person"
        # One reference box cannot represent an entire group.
        if (
            not actor
            or not anchor
            or actor == anchor
            or re.search(r"\b(group|rows?|block|line|entire|all|pair)\b", anchor)
        ):
            return None
        if side:
            return Plan("side", actor, anchor, sign[side[1]])
        if re.search(r"\b(cross|pass|driv|mov|walk|rid)\w*\b", target):
            return Plan("cross", actor, anchor)
    if (
        order
        and re.search(r"\b(bend\w*|bent|stoop\w*|crouch\w*)\b", reference)
        and re.search(r"\b(upright|standing|straighten\w*)\b", target)
    ):
        item = re.search(r"\b(?:over|for|towards?) (.+)", reference)
        place = re.search(r"\b(?:at|near|beside|by) (.+)", target)
        dest = phrase(place[1]).split() if place else []
        return Plan(
            "straighten",
            anchor=dest[-1] if dest else "",
            direction=1 if order.relation == "after" else -1,
            item=phrase(item[1]) if item else "",
        )
    if order is None:
        if re.search(
            r"\b(?:get(?:ting)?|stand(?:ing)?|stood|gets|stands|got) up\b|\bris(?:e|ing) from\b",
            target,
        ):
            return Plan("transition", direction=1)
        if re.search(r"\b(?:sit|sitting|sits|sat) down\b", target):
            return Plan("transition", direction=-1)
    walk = re.search(r"\b(?:walk\w*|mov\w*|run\w*|head\w*) (?:to the )?(left|right)\b", target)
    if walk:
        toward = re.search(r"\btowards? (.+)", target)
        dest = phrase(toward[1]).split() if toward else []
        return Plan("motion", anchor=dest[-1] if dest else "", direction=sign[walk[1]])
    return None


def cx(b):
    return (b[0] + b[2]) / 2


def height(b):
    return b[3] - b[1]


def width(b):
    return b[2] - b[0]


def horizontal_overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) / min(width(a), width(b))


def same_side(subject, anchor, direction, aligned):
    if aligned and abs(subject[3] - anchor[3]) > 0.65 * max(height(subject), height(anchor)):
        return False
    return subject[2] < anchor[0] if direction < 0 else subject[0] > anchor[2]


def same_level(actor, landmark):
    """Use foot height to reject motion on a distant plane in the image."""
    return landmark[1] - 0.45 * height(actor) <= actor[3] <= landmark[3] + 0.5 * height(actor)


def near(a, b):
    """Approximate contact with a landmark using ground position and object scale."""
    return abs(cx(a) - cx(b)) < width(b) / 2 + 0.5 * height(a) and same_level(a, b)


def match(box, others, moving=False):
    """Associate detections in one clip by foot position and relative scale."""
    h = height(box)

    def cost(b):
        dx, dy = abs(cx(box) - cx(b)) / h, abs(box[3] - b[3]) / h
        ratio = height(b) / h
        if (
            dx > (1.35 if moving else 0.4)
            or dy > 0.22
            or not (0.65 <= ratio <= 1.5 if moving else 0.5 <= ratio <= 1.9)
        ):
            return np.inf
        return dx + 2 * dy + 0.3 * abs(1 - ratio)

    best = min(others, key=cost, default=None)
    return best if best and np.isfinite(cost(best)) else None


def change(before, after):
    """Positive when the person's upper edge rises with the feet in place."""
    h = max(height(before), height(after))
    if abs(after[3] - before[3]) > 0.12 * h or abs(cx(after) - cx(before)) > 0.4 * h:
        return 0.0
    return min((before[1] - after[1]) / h, (height(after) - height(before)) / h)


def transition(before, mid, after, direction):
    if direction < 0:
        before, after = after, before
    if change(before, after) < 0.12:
        return False
    return 0.1 < (before[1] - mid[1]) / (before[1] - after[1]) < 0.9


def hue_ok(image, box, description, clothing=False):
    shades = tuple(w for w in re.findall("[a-z]+", description) if w in ImageColor.colormap)
    x, y, r, b = box
    if clothing:
        y, b = int(y + 0.18 * (b - y)), int(y + 0.60 * (b - y))
    crop = image.crop((x, y, r, max(y + 1, b)))
    if "dark" in description and np.median(np.asarray(crop.convert("L"))) > 115:
        return False
    return not shades or color_share(crop, shades) >= 0.04


def top_spaced(index, scores, count=5, gap=1.5):
    order = np.flatnonzero(np.isfinite(scores))
    selected = []
    for i in order[np.argsort(-scores[order], kind="stable")]:
        if all(
            index.ids[j] != index.ids[i] or abs(index.times[j] - index.times[i]) >= gap
            for j in selected
        ):
            selected.append(int(i))
            if len(selected) == count:
                break
    return selected


def diverse_rows(index, curves, count=8, gap=1.0):
    """Round robin across views, suppressing neighboring times within each clip."""
    streams = [top_spaced(index, curve, count=count, gap=gap) for curve in curves]
    selected = []
    for rank in range(count):
        for stream in streams:
            if rank >= len(stream):
                continue
            i = stream[rank]
            if all(
                index.ids[i] != index.ids[j] or abs(index.times[i] - index.times[j]) >= gap
                for j in selected
            ):
                selected.append(i)
                if len(selected) == count:
                    return selected
    return selected


def approaching(old, actor, destination, direction):
    """Require approach from outside the destination, rather than movement in place."""
    # A distant bystander may move the right way on another level of the
    # image. Compare the foot position with the destination at actor scale.
    if not same_level(actor, destination):
        return False
    edge = destination[0] if direction > 0 else destination[2]
    return direction * (edge - cx(actor)) >= 0 and abs(cx(actor) - cx(destination)) < abs(
        cx(old) - cx(destination)
    )


class Evidence:
    """Small per-query workspace. No lookups by query ID, filename or absolute time."""

    def __init__(self, index, detector, edge, plan, text):
        self.index, self.detector, self.edge = index, detector, edge
        self.plan, self.text = plan, text
        self.order = parse_order(text)
        self.target = (self.order.target if self.order else text).lower()
        self.frames = {}
        self.calls = 0

    def get(self, row):
        if row not in self.frames:
            image = self.index.preview(row)
            if max(image.size) > self.edge:
                image = ImageOps.contain(image, (self.edge, self.edge))
            names = tuple(x for x in (self.plan.actor, self.plan.item, self.plan.anchor) if x)
            groups = self.detector.proposals(image, names)
            self.calls += 1
            self.frames[row] = image, groups
        return self.frames[row]

    def boxes(self, row, name, floor=0.3):
        image, groups = self.get(row)
        return [b for b, z in groups[name] if z >= floor and hue_ok(image, b, name)]

    def actors(self, row):
        p = self.plan
        boxes = self.boxes(row, p.actor, 0.35)
        if p.actor != "person":
            return boxes
        desc = re.split(r"\b(?:left of|right of|towards?|across|from|behind|with)\b", self.target)[
            0
        ]
        return [b for b in boxes if hue_ok(self.get(row)[0], b, desc, True)]

    def offset(self, row, seconds):
        idx = self.index
        t = idx.times[row] + seconds
        candidates = np.flatnonzero(
            (idx.ids == idx.ids[row]) & (np.abs(idx.times - t) <= 0.6 / idx.fps)
        )
        if len(candidates):
            j = int(candidates[np.argmin(abs(idx.times[candidates] - t))])
            if (idx.times[j] - idx.times[row]) * seconds > 0:
                return j
        return None

    def mark(self, row, box, role):
        return {
            "time_s": round(float(self.index.times[row]), 6),
            "box": box,
            "size": self.get(row)[0].size,
            "role": role,
        }

    def side(self, row):
        aligned = bool(re.search(r"\bsame\b", self.target))
        refs = self.boxes(row, self.plan.anchor)
        if not refs:
            return
        for actor in self.actors(row):
            if same_side(actor, refs[0], self.plan.direction, aligned):
                return [self.mark(row, actor, "target"), self.mark(row, refs[0], "reference")]

    def cross(self, row):
        # Require motion as well as overlap. A partly obscured fixed landmark
        # can be located from two nearby observations that agree.
        p = self.plan
        actors = self.actors(row)
        if not actors:
            return
        nearby = [j for dt in (-1, 1, -2, 2) if (j := self.offset(row, dt)) is not None]
        a = actors[0]
        seen = []
        moving = None
        for j in [row, *nearby]:
            refs = self.boxes(j, p.anchor, 0.25)
            if refs:
                seen.append((j, refs[0]))
            prev = self.actors(j)
            if (
                j != row
                and prev
                and horizontal_overlap(a, prev[0]) > 0.1
                and (abs(cx(a) - cx(prev[0])) > 0.08 * width(a))
            ):
                moving = self.mark(j, prev[0], "motion")
            if not moving:
                continue
            for t, b in seen:
                stable = any(
                    k != t and horizontal_overlap(b, c) > 0.6 and abs(b[3] - c[3]) < 0.3 * height(b)
                    for k, c in seen
                )
                if (
                    (t == row or stable)
                    and horizontal_overlap(a, b) >= 0.5
                    and a[3] > b[3]
                    and a[1] < b[3]
                ):
                    return [self.mark(row, a, "target"), self.mark(t, b, "reference"), moving]

    def motion(self, row):
        p = self.plan
        earlier = self.offset(row, -1)
        if earlier is None:
            return
        for a in self.actors(row):
            old = match(a, self.actors(earlier), moving=True)
            if not old:
                continue
            # Small apparent shifts can be detector jitter or a turn in place.
            # For a slow approach look for a second step in the same direction.
            minimum = max(3, 0.12 * height(a))
            distance = p.direction * (cx(a) - cx(old))
            if distance < minimum:
                continue
            marks = [self.mark(row, a, "target"), self.mark(earlier, old, "motion")]
            if p.anchor:
                places = self.boxes(row, p.anchor)
                if not places or not approaching(old, a, places[0], p.direction):
                    continue
                if distance < 0.30 * height(a):
                    later = self.offset(row, 1)
                    if later is None:
                        continue
                    step = match(a, self.actors(later), moving=True)
                    if not step or p.direction * (cx(step) - cx(a)) < minimum:
                        continue
                    marks.append(self.mark(later, step, "continued motion"))
                marks.append(self.mark(row, places[0], "destination"))
                if self.order and re.search(r"\barriv\w*", self.order.references[0], re.IGNORECASE):
                    ref = self.order.references[0].lower()
                    j = earlier if self.order.relation == "after" else self.offset(row, 1)
                    if j is None:
                        continue
                    other_people = self.boxes(j, "person")
                    walker = old if j == earlier else match(a, other_people, moving=True)
                    others = [
                        b
                        for b in other_people
                        if b != walker
                        and near(b, places[0])
                        and hue_ok(self.get(j)[0], b, ref, True)
                    ]
                    if not others:
                        continue
                    marks.append(
                        self.mark(
                            j, others[0], "prior presence" if j == earlier else "later presence"
                        )
                    )
            return marks

    def transition(self, row):
        dt = max(0.5, 1 / self.index.fps)
        t0, t1 = self.offset(row, -dt), self.offset(row, dt)
        if t0 is None or t1 is None:
            return
        for a in self.actors(row):
            pre, post = match(a, self.actors(t0)), match(a, self.actors(t1))
            if pre and post and transition(pre, a, post, self.plan.direction):
                return [
                    self.mark(row, a, "target"),
                    self.mark(t0, pre, "before"),
                    self.mark(t1, post, "after"),
                ]

    def carried(self, row, actor):
        """Look near the torso in a person-centered crop when shoulder contact is requested."""
        x, y, r, b = actor
        margin = height(actor) // 3
        patch = self.get(row)[0].crop((x - margin, y, r + margin, b))
        patch = ImageOps.contain(patch, (256, 256))
        noun = self.plan.item.split()[-1]
        labels = ("shoulder bag", "backpack", "person") if noun == "bag" else (noun, "person")
        groups = self.detector.proposals(patch, labels)
        self.calls += 1
        for name in labels[:-1]:
            for box, score in groups[name]:
                if (
                    score >= 0.2
                    and 0.18 < cx(box) / patch.width < 0.82
                    and 0.15 < height(box) / patch.height
                    and box[1] < 0.5 * patch.height
                    and 0.28 < box[3] / patch.height < 0.85
                ):
                    sx, sy = (r - x + 2 * margin) / patch.width, height(actor) / patch.height
                    region = (
                        round(x - margin + sx * box[0]),
                        round(y + sy * box[1]),
                        round(x - margin + sx * box[2]),
                        round(y + sy * box[3]),
                    )
                    if hue_ok(self.get(row)[0], region, self.plan.item):
                        return self.mark(row, region, "carried item")

    def straighten(self, row):
        p = self.plan
        tracks = [(b, b) for b in self.actors(row) if height(b) > 1.5 * width(b)]
        if p.anchor:
            places = self.boxes(row, p.anchor)
            tracks = [(a, b) for a, b in tracks if any(near(a, place) for place in places)]
        for seconds in range(1, 5):
            j = self.offset(row, -seconds * p.direction)
            if j is None or not tracks:
                break
            people = self.boxes(j, "person")
            tracks = [(a, c) for a, b in tracks if (c := match(b, people))]
            for actor, bent in tracks:
                if change(bent, actor) < 0.18:
                    continue
                marks = [self.mark(row, actor, "target"), self.mark(j, bent, "bent")]
                if p.item:
                    floor = [
                        b
                        for b in self.boxes(j, p.item, 0.22)
                        if abs(cx(b) - cx(bent)) < 0.55 * height(bent)
                        and abs(b[3] - bent[3]) < 0.25 * height(bent)
                    ]
                    if not floor:
                        continue
                    marks.append(self.mark(j, floor[0], "item near feet"))
                    if "shoulder" in self.target:
                        held = self.carried(row, actor)
                        if not held:
                            continue
                        marks.append(held)
                return marks

    def scores(self, encoder, query_id, trace):
        idx, kind = self.index, self.plan.kind
        # For a local posture transition the track itself establishes order.
        # Don't force the clip chosen by a potentially flat reference curve.
        if kind == "straighten":
            scene, detail = view_prompts(self.text)
            return 0.5 * (
                idx.vectors @ encoder.text(self.text)
                + idx.scores(encoder.text(scene), encoder.text(detail))
            )
        if self.order:
            scores = ordered_best(idx, query_id, self.order, encoder, trace, return_curve=True)
        else:
            scores = idx.vectors @ encoder.text(self.text)
        if kind in ("cross", "transition"):
            scene, detail = view_prompts(self.order.target if self.order else self.text)
            regions = idx.scores(encoder.text(scene), encoder.text(detail))
            return 0.5 * (scores + regions) if self.order else regions
        return scores

    def candidates(self, scores, encoder):
        if self.plan.kind not in {"side", "motion"} or self.order:
            return top_spaced(self.index, scores, gap=0.5 if self.plan.kind == "cross" else 1.5)
        # The overview can contain both objects while a motion crop gives
        # stronger evidence for a small actor. Verify on the same full frame.
        curves = [scores]
        if self.plan.kind == "motion":
            actor = re.split(r"\b(?:walk|run|head|mov)\w*", self.target)[0].strip()
            actor = re.sub(r"^(?:find|show|locate) (?:me )?", "", actor)
            actor = re.sub(r"^(?:the|a|an) ", "", actor)
            if actor:
                # An actor-only prompt drops the location. Use it to find
                # additional times within the most likely scene.
                focus = self.index.vectors @ encoder.text(actor)
                scene = self.index.ids[np.argmax(scores)]
                curves.append(np.where(self.index.ids == scene, focus, -np.inf))
            return diverse_rows(self.index, curves, count=12)
        if self.index.tiles is not None:
            curves.append(self.index.scores(*encoder.texts(list(view_prompts(self.text)))))
        return diverse_rows(self.index, curves)

    def search(self, encoder, query_id, trace):
        scores = self.scores(encoder, query_id, trace)
        kind = self.plan.kind
        check = getattr(self, kind)
        records = []
        result = {"id": query_id, "status": "NOT_FOUND"}
        for row in self.candidates(scores, encoder):
            answer = self.index.answer(query_id, row, scores[row])
            marks = check(row)
            records.append(
                {
                    "video": answer["video_id"],
                    "time": answer["time_s"],
                    "score": answer["score"],
                    "reason": "pass" if marks else "relation unsupported",
                    "evidence": marks or [],
                }
            )
            if marks:
                result = answer
                break
        if trace is not None:
            trace.append(
                {
                    "id": query_id,
                    "operator": kind,
                    "subject": {"noun": self.plan.actor},
                    "candidates": records,
                    "detector_calls": self.calls,
                }
            )
        return result
