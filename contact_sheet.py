"""Render the returned frames for manual inspection, independent of model inference."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from main import read_queries
from retrieval import decoded_frames, videos_in


def fetch_frames(folder, answers):
    paths = {p.stem: p for p in videos_in(folder)}
    wanted = defaultdict(set)
    for a in answers:
        if a.get("status") != "NOT_FOUND":
            wanted[a["video_id"]].add(a["time_s"])
    frames = {}
    for video_id, times in wanted.items():
        for t, frame in decoded_frames(paths[video_id]):
            key = round(float(t), 6)
            if key in times:
                frames[video_id, key] = ImageOps.pad(frame.to_image(), (704, 396))
                times.remove(key)
                if not times:
                    break
        if times:
            raise ValueError(f"No exact frame for {video_id} at {times}")
    return frames


def font(size, bold=False):
    for family in (("DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold
                   else ("DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def wrap(text, face, width):
    lines = [""]
    for word in text.split():
        line = (lines[-1] + " " + word).strip()
        if face.getlength(line) > width and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = line
    return "\n".join(lines)


def render(folder, queries, answers):
    if [q["id"] for q in queries] != [a["id"] for a in answers]:
        raise ValueError("Query IDs must match answer IDs in order")
    frames = fetch_frames(folder, answers)
    ink, accent, muted = "#132c38", "#026d66", "#495f6d"
    height = 120 + 428 * len(answers)
    canvas = Image.new("RGB", (1120, height), "#f7f8f6")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1120, 88), fill=ink)
    draw.text((26, 20), "Video search", font=font(36, True), fill="white")
    draw.text((1090, 44), "TOP FRAME PER QUERY", font=font(18, True),
              anchor="rm", fill="#bdeee4")
    body = font(24)
    for i, (q, answer) in enumerate(zip(queries, answers)):
        y = 104 + 428 * i
        found = answer["status"] == "FOUND"
        if found:
            video, t = answer["video_id"], answer["time_s"]
            canvas.paste(frames[video, t], (392, y))
            label = f"{video}   /   {t:g} s"
        else:
            label = "NOT_FOUND"
            draw.rectangle((392, y, 1096, y+395), fill="#e8eeef")
            draw.text((744, y+198), "No frame returned", font=font(25), fill=muted, anchor="mm")
        draw.text((26, y + 14), str(q["id"]), font=font(22, True), fill=accent)
        draw.text((26, y + 61), label, font=font(32, True), fill=ink)
        draw.multiline_text((26, y + 132), wrap(q["text"], body, 336), font=body,
                            spacing=9, fill=ink)
        if found:
            draw.text((26, y + 350), f"Ranking score    {answer['score']:.4f}",
                  font=font(20), fill=muted)
        draw.line((26, y + 412, 1096, y + 412), fill="#c6d4d0", width=2)
    draw.text((26, height - 19), "MEVA   /   Kitware and IARPA   /   CC BY 4.0   /   "
              "Excerpts by AI2SEE   /   See CREDIT.txt", font=font(16), fill=muted, anchor="lm")
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=Path("queries.json"))
    parser.add_argument("--answers", type=Path, default=Path("answers.json"))
    parser.add_argument("--out", type=Path, default=Path("contact_sheet.png"))
    args = parser.parse_args()
    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    sheet = render(args.videos, read_queries(args.queries), answers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=94)
