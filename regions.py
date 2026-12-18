"""Image-only proposals for fixed-camera footage. No video-specific coordinates."""
import re
from collections import deque

import numpy as np
from PIL import Image


def view_prompts(text):
    caption = re.sub(r"^(?:find|show)(?: me)?\s+", "", text.strip(), flags=re.I)
    caption = caption.rstrip(".")
    return f"a surveillance image of {caption}.", f"a video of {caption}."


class MovingRegions:
    """Propose two crops from a trailing background model, reset for each video."""

    def __init__(self, fps):
        self.history = deque(maxlen=12 * fps)

    def boxes(self, image):
        width, height = image.size
        thumb = image.resize((96, 54), Image.Resampling.BILINEAR)
        rgb = np.asarray(thumb, dtype=np.float32)
        background = np.mean(self.history, axis=0) if self.history else rgb
        self.history.append(rgb)
        # Discount small compression and illumination changes in 8-bit RGB.
        delta = np.maximum(0, np.abs(rgb - background).mean(axis=2) - 14)
        # Box sums over 11 x 11 neighborhoods, with zero padding at the edges.
        integral = np.pad(delta, ((6, 5), (6, 5))).cumsum(0).cumsum(1)
        mass = (integral[11:, 11:] + integral[:-11, :-11]
                - integral[11:, :-11] - integral[:-11, 11:])

        side = max(1, round(min(width, height) * 0.45))
        boxes = []
        for i in range(2):
            y, x = np.unravel_index(mass.argmax(), mass.shape)
            if mass[y, x] > 0:
                cx = round((x + .5) * width / mass.shape[1])
                cy = round((y + .5) * height / mass.shape[0])
                # Suppress the first peak so the next crop can cover a different area.
                mass[max(0, y-12):y+13, max(0, x-12):x+13] = -1
            else:
                # First frame or no residual motion. Cover opposing halves.
                ratio = .25 if i == 0 else .75
                if boxes:
                    left, top, right, bottom = boxes[0]
                    first = (left + right) / width if width >= height else (top + bottom) / height
                    ratio = .25 if first >= 1 else .75
                cx = round(width * ratio) if width >= height else width // 2
                cy = round(height * ratio) if height > width else height // 2
            x0 = min(width-side, max(0, cx-side//2))
            y0 = min(height-side, max(0, cy-side//2))
            boxes.append((x0, y0, x0+side, y0+side))
        return boxes
