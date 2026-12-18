"""Plot the first temporal search trace from a saved Stage 1 benchmark."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from contact_sheet import font
from retrieval import Encoder, Index
from temporal import smooth


def plot(index, encoder, check):
    rows = index.ids == check["video_id"]
    times = index.times[rows]
    duration = times[-1] + 1 / index.fps
    events = check["events"]
    if not events:
        raise ValueError("No measured intervals for this query")
    names = check["references"] + ["Target"]
    prompts = check["references"] + [check["target"]]
    spans = [(e["start_s"], e["end_s"]) for e in events] + [check["eligible_s"]]
    peaks = [e["peak_s"] for e in events] + [check["chosen_s"]]
    height = 222 + 158 * len(names)
    canvas = Image.new("RGB", (1420, height), "#fafbf9")
    draw = ImageDraw.Draw(canvas)
    dark, muted = "#152f3c", "#445e70"
    draw.text((34, 24), f'{check["id"]}   /   {check["video_id"]}      Why this frame won',
              font=font(35, True), fill=dark)
    draw.text((34, 82), check["target"], font=font(24), fill=dark)
    draw.text((1380, 36), f'{check["chosen_s"]:g} s selected',
              font=font(30, True), fill="#006d60", anchor="ra")

    def x(t):
        return int(295 + 1080 * t / duration)

    for i, (name, prompt, span, peak) in enumerate(zip(names, prompts, spans, peaks)):
        target = i == len(events)
        color = "#006d60" if target else "#305f93"
        top = 144 + 158 * i
        values = index.vectors[rows] @ encoder.text(prompt)
        if not target:
            values = smooth(times, values, index.fps)
        lo, hi = values.min(), values.max()
        draw.rectangle((x(span[0]), top, x(span[1]), top + 120),
                       fill="#c7ece2" if target else "#d8e6f6")
        for tick in np.linspace(0, duration, 7):
            draw.line((x(tick), top, x(tick), top + 120), fill="#d0d9df", width=1)
            if target:
                draw.text((x(tick), top + 131), f"{tick:g}s", font=font(18), fill=muted, anchor="ma")
        draw.text((34, top + 8), name.capitalize(), font=font(26, True), fill=color)
        draw.text((34, top + 50), "Eligible frames" if target else "Estimated span",
                  font=font(19), fill=muted)
        draw.text((34, top + 78), f"{span[0]:g} to {span[1]:g} s", font=font(21, True), fill=dark)
        for val, ypos in ((hi, top + 12), (lo, top + 108)):
            draw.text((281, ypos), f"{val:.3f}", font=font(17), anchor="rm", fill=muted)
        points = [(x(t), int(top + 108 - 96 * (v - lo) / max(hi - lo, 1e-8)))
                  for t, v in zip(times, values)]
        draw.line(points, fill=color, width=4, joint="curve")
        px, py = points[int(np.argmin(abs(times - peak)))]
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=color, outline="white", width=2)
        draw.text((px, top - 19), f"{peak:g} s", font=font(19, True), fill=color, anchor="mm")
    draw.text((34, height - 42), "Each row has its own cosine scale. Blue shows smoothed reference "
              "scores. Green shows the target score and its search window.",
              font=font(19), fill=muted)
    return canvas


if __name__ == "__main__":
    trace = json.loads(Path("results/search.json").read_text())["temporal_checks"][0]
    plot(Index.load(Path("index")), Encoder("auto"), trace).save("results/timeline.png")
