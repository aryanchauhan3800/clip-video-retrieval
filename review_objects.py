"""Show the pixel evidence used by verification from the saved index and traces."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from markers import font
from retrieval import Index
from speed_study import ROOT, data


def examples():
    # Select by review outcome only, after prediction. No query-specific boxes.
    for group in ("dev", "audit"):
        folder = ROOT/group
        with (folder/"comparison.csv").open() as f:
            rows = list(csv.DictReader(f))
        if group == "dev":
            old = data(ROOT/"fresh/answers.json")
            keep = [a["status"] != r["stage3_status"] for a, r in zip(old, rows, strict=True)]
        else:
            keep = [r["expected"] != "absent" for r in rows]
        run = data(folder/"search.json")
        rule = run["rule"]
        for show, row, record in zip(keep, rows, run["checks"], strict=True):
            if not show:
                continue
            assert row["id"] == record["id"]
            frames = [c for c in record["candidates"] if c["checked"] and c["boxes"]]
            c = next((c for c in frames if c["reason"] == "pass"), frames[0])
            box = c["boxes"][0]
            if record["subject"]["colors"]:
                valid = [b for b in c["boxes"] if b["confidence"] >= rule["box_floor"]]
                box = max(valid, key=lambda b: b["color_share"], default=box)
            yield row, c, box, rule["preview_edge"]


def render(index):
    rows = list(examples())
    h, w = 330, 1320
    ink, green, brown = "#122f3a", "#00685d", "#ac461d"
    page = Image.new("RGB", (w, 202 + h*len(rows)), "#f4f8f7")
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, w, 115), fill=ink)
    draw.text((30, 18), "What the verifier saw", font=font(36, True), fill="white")
    draw.text((30, 69), "Changed decisions on the ten known questions, then all real targets from the six new ones.",
              font=font(23), fill="#a7e8d9")
    for i, (row, c, b, edge) in enumerate(rows):
        y = 138+i*h
        match, = np.flatnonzero((index.ids == c["video"]) &
                                np.isclose(index.times, c["time"], atol=1e-6, rtol=0))
        view = index.preview(match)
        if max(view.size) > edge:
            view = ImageOps.contain(view, (edge, edge))
        x1, y1, x2, y2 = b["box"]
        region = view.crop(b["box"])
        crop = ImageOps.pad(region, (222, 218), method=Image.Resampling.NEAREST, color="#e4eceb")
        page.paste(crop, (570, y+35))
        mark = ImageDraw.Draw(view)
        mark.rectangle((x1-4, y1-4, x2+3, y2+3), outline="black", width=4)
        mark.rectangle((x1-3, y1-3, x2+2, y2+2), outline="#5cffe1", width=2)
        page.paste(view, (30, y))
        draw.text((681, y+269), f"{x2-x1} × {y2-y1} pixels", font=font(19), fill=ink, anchor="mm")
        good = row["stage3_review"] in ("in window", "correct rejection")
        color = green if good else brown
        status = {"lost positive": "Missed real object", "correct rejection": "Correct rejection",
                  "in window": "Correct frame"}.get(row["stage3_review"], row["stage3_review"])
        draw.text((822, y+16), row["id"]+"    /    "+row["subject"], font=font(28, True), fill=ink)
        draw.text((822, y+63), f'{c["video"]} at {c["time"]:g} s    ·    box {b["confidence"]:.3f}',
                  font=font(21), fill=ink)
        if "competition" in b:
            comp = b["competition"]
            lines = [f'Target  {comp["target"]:.4f}', f'Best rival  {comp["rival"]}  {comp["rival_score"]:.4f}',
                     f'Lead  {comp["margin"]:+.4f}    /    needed  +0.0100']
        else:
            lines = [f'Matching color  {b["color_share"]:.1%}', "Required share  5%", "Color check passed"]
        for j, line in enumerate(lines):
            draw.text((822, y+110+34*j), line, font=font(21), fill=ink)
        draw.text((822, y+237), status, font=font(25, True), fill=color)
        draw.line((30, y+307, w-30, y+307), fill="#b8cdca", width=2)
    draw.text((30, page.height-56), "One checked frame per query. Rejections show the first checked candidate. Enlarged crops preserve the original pixels.",
              font=font(18), fill=ink)
    draw.text((30, page.height-29), "MEVA   /   Kitware and IARPA   /   CC BY 4.0   /   Excerpts by AI2SEE   /   See CREDIT.txt",
              font=font(16), fill=ink)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    args = parser.parse_args()
    render(Index.load(args.index)).save(ROOT/"object-review.jpg", quality=95, subsampling=0)
