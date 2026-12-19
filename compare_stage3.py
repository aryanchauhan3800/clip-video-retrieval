"""Render exact saved predictions for human review after inference."""
import argparse
import base64
import csv
import io
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from contact_sheet import font, wrap
from markers import load_markers, marked, marker
from retrieval import decoded_frames, videos_in


def stamp(answer):
    return f"{answer['video_id']}   /   {answer['time_s']:g} s"


def frames_for(folder, answers):
    """Decode each source once for presentation. Store only the selected stills."""
    wanted = defaultdict(set)
    for a in answers:
        if a["status"] == "FOUND":
            wanted[a["video_id"]].add(a["time_s"])
    frames = {}
    for path in videos_in(folder):
        times = wanted[path.stem]
        if not times:
            continue
        for t, frame in decoded_frames(path):
            key = round(float(t), 6)
            if key in times:
                buf = io.BytesIO()
                frame.to_image().save(buf, format="JPEG", quality=94, subsampling=0)
                frames[path.stem, key] = buf.getvalue()
                times.remove(key)
                if not times:
                    break
        if times:
            raise ValueError(f"Missing {path.stem} frames at {times}")
    return frames


def evidence(check):
    subject = check["subject"]
    name = " ".join([*subject["colors"], subject["noun"]])
    counts = Counter(c["reason"] for c in check["candidates"])
    return name, "   ·   ".join(f"{s.capitalize()} × {n}" for s, n in counts.items()) or "No eligible frames"


def sheet(rows, frames):
    ink, teal, muted, orange = "#102d3b", "#00695f", "#405968", "#a44018"
    w, h = 1440, 506
    im = Image.new("RGB", (w, 128+h*len(rows)), "#f8faf9")
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, w, 76), fill=ink)
    for x, title, color in [(30, "Stage 2   /   Best match", "white"),
                            (730, "Stage 3   /   After verification", "#9fe4d1")]:
        draw.text((x, 37), title, font=font(30, True), fill=color, anchor="lm")
    for i, (q, a, b, check, _, location) in enumerate(rows):
        y = 90 + i*h
        draw.text((30, y), str(q["id"]), font=font(25, True), fill=teal)
        draw.multiline_text((113, y), wrap(q["text"], font(23), w-145),
                            font=font(23), fill=ink, spacing=2)
        for x, answer in ((30, a), (730, b)):
            if answer["status"] == "FOUND":
                key = (answer["video_id"], answer["time_s"])
                with Image.open(io.BytesIO(frames[key])) as frame:
                    view = ImageOps.pad(frame, (680, 383))
                    im.paste(marked(view, location if answer is b else None), (x, y+58))
                draw.text((x, y+452), stamp(answer), font=font(24, True), fill=ink)
                draw.text((x+678, y+466), f"Score  {answer['score']:.4f}", font=font(21),
                          fill=muted, anchor="rm")
            else:
                name, counts = evidence(check)
                draw.rectangle((x, y+58, x+679, y+440), fill="#f7ede5")
                draw.text((x+340, y+177), "NOT_FOUND", font=font(36, True), fill=orange, anchor="mm")
                draw.text((x+340, y+238), name, font=font(30), fill=ink, anchor="mm")
                draw.multiline_text((x+340, y+300), wrap(counts, font(22), 615),
                                    font=font(22), fill=muted, anchor="mm", align="center")
                draw.text((x, y+452), "No frame returned", font=font(24, True), fill=orange)
        draw.line((30, y+490, w-30, y+490), fill="#c4d3d1", width=2)
    draw.text((30, im.height-31), "MEVA   /   Kitware and IARPA   /   CC BY 4.0   /   "
              "Excerpts by AI2SEE   /   See CREDIT.txt", font=font(17), fill=muted)
    return im


def gallery(rows, frames, dest, heading=None):
    images = {f"f{i}": base64.b64encode(value).decode() for i, value in enumerate(frames.values())}
    refs = {key: f"f{i}" for i, key in enumerate(frames)}
    cards = []
    for q, a, b, check, review, location in rows:
        name, counts = evidence(check)
        rejected = b["status"] == "NOT_FOUND"
        category = "rejected" if rejected else "changed" if a != b else "same"
        label = dict(rejected="No frame returned", changed="Different frame", same="Same frame")[category]
        title = escape(str(q["id"]))+"  ·  "+escape(q["text"])
        verdict = review["stage3_review"]
        if verdict in {"false match", "lost positive", "outside window"}:
            label = verdict.capitalize()
        body = []
        for stage, result in (("Stage 2", a), ("Stage 3", b)):
            if result["status"] == "FOUND":
                ref = refs[result["video_id"], result["time_s"]]
                meta = escape(f"{stage}    /    {stamp(result)}")
                overlay = ""
                if result is b and location and location["boxes"]:
                    with Image.open(io.BytesIO(frames[result["video_id"], result["time_s"]])) as source:
                        layer = marker(location, source.size)
                    buffer = io.BytesIO()
                    layer.save(buffer, format="PNG", optimize=True)
                    data = base64.b64encode(buffer.getvalue()).decode()
                    left, top, right, bottom = location["boxes"][0]["box"]
                    width, height = location["size"]
                    fx = (left+right)/(2*width)
                    fy = (top+bottom)/(2*height)
                    desc = escape(location["label"])
                    if location["kind"] == "context":
                        desc += " (context only)"
                    overlay = (f'<img class="location" src="data:image/png;base64,{data}" '
                               f'data-x="{fx}" data-y="{fy}" alt="Estimated location of {desc}">')
                body.append(f'<section><h3>{meta}<small>{result["score"]:.4f}</small></h3>'
                            f'<button class="open" aria-label="Enlarge {meta}"><img data-ref="{ref}" '
                            f'loading="lazy" alt="{meta}">{overlay}</button></section>')
            else:
                body.append(f'<section><h3>{stage}</h3><div class="no"><strong>NOT_FOUND</strong>'
                            f'<span>{escape(name)}</span><span>{escape(counts)}</span></div></section>')
        group = {"cal": "Calibration", "eval": "Original evaluation", "new": "First test",
                 "dev": "Development retest", "audit": "Frozen audit"}[review["split"]]
        detail = " &nbsp;·&nbsp; "+escape(review["check"]) if "check" in review else ""
        cards.append(f'<article data-state="{category}" data-review="{review["stage3_review"]}">'
                     f'<header><h2>{title}</h2><span>{label}</span></header>'
                     f'<div class="pair">{"".join(body)}</div><p>Local review &nbsp;·&nbsp; '
                     f'{review["stage3_review"].capitalize()} &nbsp;·&nbsp; '
                     f'{group}{detail}</p></article>')
    layout = Path("docs/comparison_template.html").read_text()
    if heading:
        layout = layout.replace("Stage 2 and Stage 3 video results", heading+" · Stage 2 and Stage 3")
        layout = layout.replace("Boxes are added", '<span class="key wrong">False match</span>Boxes are added')
    dest.write_text(layout.replace("<!--CARDS-->", "".join(cards))
                    .replace("<!--CREDIT-->", escape(Path("CREDIT.txt").read_text()))
                    .replace("/*IMAGES*/{}", json.dumps(images)), encoding="utf-8")


def overview(rows, frames, heading):
    """Display rejected candidates as context, with the decision clearly labeled."""
    width, height = 660, 478
    ink, teal, dark = "#132e3c", "#00685d", "#465b63"
    canvas = Image.new("RGB", (width*2+48, 153+height*((len(rows)+1)//2)), "#f3f7f5")
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, canvas.width, 98), fill=ink)
    d.text((36, 18), "Stage 3    /    "+heading, font=font(34, True), fill="white")
    d.text((36, 63), "For a rejection, the picture shows Stage 2’s candidate for review.",
           font=font(20), fill="#a6ead9")
    correct = sum(r[4]["stage3_review"] in {"correct rejection", "in window"} for r in rows)
    d.text((canvas.width-36, 46), f"{correct} / {len(rows)} correct", anchor="rm",
           font=font(29, True), fill="white")
    for i, (q, a, b, _, grade, location) in enumerate(rows):
        x, y = 36 + width*(i%2), 120 + height*(i//2)
        verdict = grade["stage3_review"]
        rejection = b["status"] == "NOT_FOUND"
        color = teal if verdict in {"correct rejection", "in window"} else "#ab411b"
        selected = a if rejection else b
        title = wrap(q["text"], font(21), 556)
        d.text((x, y), q["id"], fill=color, font=font(22, True))
        d.multiline_text((x+65, y), title, font=font(21), fill=ink, spacing=3)
        with Image.open(io.BytesIO(frames[selected["video_id"], selected["time_s"]])) as source:
            view = ImageOps.pad(source, (636, 358))
            canvas.paste(marked(view, location), (x, y+58))
        status = {"lost positive": "Missed real match", "in window": "Correct frame"}.get(
            verdict, verdict.capitalize())
        d.text((x, y+426), status, fill=color, font=font(20, True))
        prefix = "Rejected   ·   Stage 2 " if rejection else "Returned   ·   "
        d.text((x+636, y+438), prefix+stamp(selected), fill=dark, font=font(19), anchor="rm")
        d.line((x, y+461, x+636, y+461), fill="#c0d0cd")
    d.text((36, canvas.height-31), "MEVA   /   Kitware and IARPA   /   CC BY 4.0   /   "
           "Excerpts by AI2SEE   /   See CREDIT.txt", font=font(17), fill=dark)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--gallery", type=Path)
    group = parser.add_mutually_exclusive_group()
    for subset in ("fresh", "dev", "audit"):
        group.add_argument("--"+subset, dest="subset", action="store_const", const=subset)
    parser.add_argument("--locations", type=Path, help="Optional output from localize.py")
    args = parser.parse_args()
    root = Path("results/stage3")
    heading = {"fresh": "First test of ten questions", "dev": "Development retest",
               "audit": "Six frozen questions"}.get(args.subset)
    if args.subset:
        root = root/args.subset
    before = json.loads((root/("always.json" if args.subset else "baseline/answers.json")).read_text())
    after = json.loads(((root if args.subset else Path("."))/"answers.json").read_text())
    checks = json.loads((root/"search.json").read_text())["checks"]
    source = "audit" if args.subset == "audit" else "fresh"
    queries = json.loads(Path(f"evaluation/{source}-queries.json" if args.subset else "queries.json").read_text())
    reviews = list(csv.DictReader((root/"comparison.csv").read_text().splitlines()))
    locations = load_markers(args.locations, queries, after)
    rows = list(zip(queries, before, after, checks, reviews, locations, strict=True))
    if any(len({d["id"] for d in group[:5]}) != 1 for group in rows):
        raise ValueError("Inconsistent query order")
    # Flag wrong detections in the review only. Preserve the raw prediction.
    rows = [(q, a, b, check, grade,
             dict(loc, kind="false", label="False match · "+loc["label"])
             if loc and loc["boxes"] and grade["stage3_review"] == "false match" else loc)
            for q, a, b, check, grade, loc in rows]
    frames = frames_for(args.videos, before + after)
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        name = f"{group[0][0]['id']}-{group[-1][0]['id']}.jpg"
        sheet(group, frames).save(root/name, quality=94, subsampling=0)
    if args.subset:
        overview(rows, frames, heading).save(root/"overview.jpg", quality=94, subsampling=0)
    if args.gallery:
        args.gallery.parent.mkdir(exist_ok=True, parents=True)
        gallery(rows, frames, args.gallery, heading)


if __name__ == "__main__":
    main()
