"""Score saved answers and render top-ranked pairs. This tool never feeds labels to search."""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from contact_sheet import fetch_frames, font, wrap
from evaluate import hit
from main import read_queries


def load_answers(path, queries):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if [a["id"] for a in rows] != [q["id"] for q in queries]:
        raise ValueError(f"Different query IDs or order in {path}")
    return rows


def compare(queries, before, after, labels):
    """Evaluate the exact two saved top-1 lists against one fixed set of intervals."""
    if [label["id"] for label in labels] != [q["id"] for q in queries]:
        raise ValueError("Labels must match queries in order")
    for q, a, b, label in zip(queries, before, after, labels, strict=True):
        row = {"id": q["id"]}
        for prefix, pred in (("baseline", a), ("candidate", b)):
            if pred["id"] != q["id"]:
                raise ValueError("Unpaired predictions")
            for key in ("video_id", "time_s", "score"):
                row[f"{prefix}_{key}"] = pred[key]
            row[f"{prefix}_hit"] = int(pred["status"] == "FOUND" and hit(label, pred))
        yield row


def sheet(frames, triples):
    """Full, equally sized frames from the original MP4s, without a manual crop."""
    ink, teal, muted = "#132c38", "#006b63", "#415667"
    height = 132 + 500 * len(triples)
    canvas = Image.new("RGB", (1480, height), "#f9faf8")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1480, 82), fill=ink)
    draw.text((24, 24), "Before   /   Full frame", font=font(30, True), fill="white")
    draw.text((752, 24), "After   /   Region search", font=font(30, True), fill="#a4ecdf")
    draw.text((1454, 42), "RANK 1", font=font(20, True), fill="white", anchor="rm")
    for i, (q, a, b) in enumerate(triples):
        y = 93 + 500 * i
        draw.text((24, y), q["id"], font=font(25, True), fill=teal)
        face = font(22)
        draw.text((107, y + 1), wrap(q["text"], face, 1330), font=face, fill=ink)
        for x, pred in ((24, a), (752, b)):
            key = (pred["video_id"], pred["time_s"])
            canvas.paste(frames[key], (x, y + 44))
            draw.text((x, y + 450), f"{key[0]}   /   {key[1]:g} s",
                      font=font(23, True), fill=ink)
            draw.text((x+704, y + 450), f"Score  {pred['score']:.4f}", anchor="ra",
                      font=font(20), fill=muted)
        draw.line((24, y + 487, 1456, y + 487), fill="#b5c9c9", width=2)
    draw.text((24, height-31), "MEVA   /   Kitware and IARPA   /   CC BY 4.0   /   "
              "AI2SEE excerpts. See CREDIT.txt. Scores use different ranking rules.",
              font=font(18), fill=muted)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=Path("results/stage2/queries.json"))
    parser.add_argument("--baseline", type=Path, default=Path("results/stage2/baseline/answers.json"))
    parser.add_argument("--answers", type=Path, default=Path("results/stage2/answers.json"))
    parser.add_argument("--labels", type=Path, default=Path("evaluation/stage2.json"))
    parser.add_argument("--out", type=Path, default=Path("results/stage2"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    queries = read_queries(args.queries)
    before = load_answers(args.baseline, queries)
    after = load_answers(args.answers, queries)
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    rows = list(compare(queries, before, after, labels))
    with (args.out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for group, data in (("Original", rows[:5]), ("New", rows[5:]), ("All", rows)):
        totals = [sum(r[f"{method}_hit"] for r in data) for method in ("baseline", "candidate")]
        print(f"{group}: {totals[0]}/{len(data)} -> {totals[1]}/{len(data)}")
    frames = fetch_frames(args.videos, before + after)
    triples = list(zip(queries, before, after, strict=True))
    for name, group in (("original", triples[:5]), ("objects", triples[5:9]),
                        ("interactions", triples[9:])):
        if group:
            sheet(frames, group).save(args.out / f"{name}.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    main()
