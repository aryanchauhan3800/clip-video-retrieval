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


def gallery(rows, frames, dest):
    images = {f"f{i}": base64.b64encode(value).decode() for i, value in enumerate(frames.values())}
    refs = {key: f"f{i}" for i, key in enumerate(frames)}
    cards = []
    for q, a, b, check, review, location in rows:
        name, counts = evidence(check)
        rejected = b["status"] == "NOT_FOUND"
        category = "rejected" if rejected else "changed" if a != b else "same"
        label = dict(rejected="No frame returned", changed="Different frame", same="Same frame")[category]
        title = escape(str(q["id"]))+"  ·  "+escape(q["text"])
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
        cards.append(f'<article data-state="{category}" data-review="{review["stage3_review"]}">'
                     f'<header><h2>{title}</h2><span>{label}</span></header>'
                     f'<div class="pair">{"".join(body)}</div><p>Local review &nbsp;·&nbsp; '
                     f'{review["stage3_review"].capitalize()} &nbsp;·&nbsp; '
                     f'{("Calibration" if review["split"] == "cal" else "Evaluation")}</p></article>')
    layout = Path("docs/comparison_template.html").read_text()
    dest.write_text(layout.replace("<!--CARDS-->", "".join(cards))
                    .replace("<!--CREDIT-->", escape(Path("CREDIT.txt").read_text()))
                    .replace("/*IMAGES*/{}", json.dumps(images)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--gallery", type=Path)
    parser.add_argument("--locations", type=Path, help="Optional output from localize.py")
    args = parser.parse_args()
    root = Path("results/stage3")
    before = json.loads((root/"baseline/answers.json").read_text())
    after = json.loads(Path("answers.json").read_text())
    checks = json.loads((root/"search.json").read_text())["checks"]
    queries = json.loads(Path("queries.json").read_text())
    reviews = list(csv.DictReader((root/"comparison.csv").read_text().splitlines()))
    locations = load_markers(args.locations, queries, after)
    rows = list(zip(queries, before, after, checks, reviews, locations, strict=True))
    if any(len({d["id"] for d in group[:5]}) != 1 for group in rows):
        raise ValueError("Inconsistent query order")
    frames = frames_for(args.videos, before + after)
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        name = f"{group[0][0]['id']}-{group[-1][0]['id']}.jpg"
        sheet(group, frames).save(root/name, quality=94, subsampling=0)
    if args.gallery:
        args.gallery.parent.mkdir(exist_ok=True, parents=True)
        gallery(rows, frames, args.gallery)


if __name__ == "__main__":
    main()
