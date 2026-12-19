"""Transparent review overlays in the same coordinate system as the source image."""
import json

from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    for family in (("DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold
                   else ("DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def load_markers(path, queries, answers):
    if path is None:
        return [None] * len(queries)
    records = json.loads(path.read_text())["locations"]
    for record, q, a in zip(records, queries, answers, strict=True):
        if record["query"] != q or record["answer"] != a:
            raise ValueError("Locations do not match the saved queries and answers. Rerun localize.py.")
        if a["status"] == "NOT_FOUND" and record["boxes"]:
            raise ValueError("Rejected answers cannot have location boxes")
    return records


def marker(record, size, *, padded=False):
    """Return a separate layer, including any padding used for a contact sheet."""
    w, h = size
    layer = Image.new("RGBA", size)
    if not record or not record["boxes"]:
        return layer
    sw, sh = record["size"]
    sx, sy = w / sw, h / sh
    if padded:
        sx = sy = min(sx, sy)
    dx, dy = (w-sw*sx)/2, (h-sh*sy)/2
    u = min(w/680, h/383)
    draw = ImageDraw.Draw(layer)
    context = record["kind"] == "context"
    ink = "#082334"
    tint = {"context": "#ffbe57", "false": "#ff9987"}.get(record["kind"], "#42ffda")
    edge = max(2, round(2.6*u))
    outer = max(1, round(1.45*u))
    rects = []
    for detection in record["boxes"]:
        x0,y0,x1,y1 = detection["box"]
        # Draw outside the detection, especially for tiny objects.
        pad = edge + 2*outer + max(1, round(2*u))
        rect = (max(0, round(dx+sx*x0)-pad), max(0, round(dy+sy*y0)-pad),
                min(w-1, round(dx+sx*x1)+pad), min(h-1, round(dy+sy*y1)+pad))
        rects.append(rect)
        x,y,r,b = rect
        draw.rectangle(rect, outline=ink, width=edge+2*outer)
        draw.rectangle((x+outer,y+outer,r-outer,b-outer), outline=tint, width=edge)
    # Label one box in a group, away from the center of the object.
    text = record["label"].capitalize() + ("  ·  context only" if context else "")
    face = font(max(11, round(15*u)), True)
    tw, th = round(face.getlength(text)+18*u), round(26*u)
    x,y,r,b = min(rects, key=lambda rect: rect[1])
    cx = (x+r)//2
    gap = round(20*u)
    left = max(0, min(w-tw, cx-tw//2))
    above = y >= th+gap
    top = y-gap-th if above else min(h-th, b+gap)
    anchor = y if above else b
    line = [(cx,anchor),(cx,top+th if above else top)]
    draw.line(line, fill=ink, width=edge+2*outer)
    draw.line(line, fill=tint, width=edge)
    draw.rounded_rectangle((left,top,left+tw,top+th), radius=round(5*u),
                           fill=tint, outline=ink, width=outer)
    draw.text((left+tw/2,top+th/2), text, font=face, fill=ink, anchor="mm")
    return layer


def marked(frame, location):
    if not location or not location["boxes"]:
        return frame
    layer = marker(location, frame.size, padded=True)
    view = frame.copy()
    view.paste(layer, mask=layer)
    return view
