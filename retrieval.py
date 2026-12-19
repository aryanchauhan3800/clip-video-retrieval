"""Frame sampling, CLIP encoding and exact cosine search."""
import re
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageOps

from regions import MovingRegions

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def target_clause(text):
    """For 'A after B' or 'Before B, A', match the visible action A.

    This is a single-frame heuristic. It cannot establish the order of events.
    """
    parts = re.split(r"\b(?:after|before)\b", text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 1:
        return text
    prefix, context = parts
    if prefix.strip():
        return prefix.rstrip(" ,")
    return context.partition(",")[2].strip() or text


def videos_in(folder):
    if not folder.is_dir():
        raise ValueError(f"Missing video directory: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    if not files:
        raise ValueError(f"No MP4 files in {folder}")
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Duplicate video IDs")
    return files


def decoded_frames(path):
    """Use the container's video start when available, else the first displayed PTS."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start = (stream.start_time * stream.time_base
                 if stream.start_time is not None else None)
        decoded = False
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing timestamp in {path.name}")
            pts = frame.pts * frame.time_base
            if start is None:
                start = pts
            # Ignore pre-roll samples before the declared presentation origin.
            if pts < start:
                continue
            decoded = True
            yield pts - start, frame
        if not decoded:
            raise ValueError(f"No decoded frames in {path.name}")


def sample(frames, fps):
    """Take the first frame at or after each grid point, skipping empty intervals."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    target = Fraction(0)
    for time_s, frame in frames:
        if time_s >= target:
            yield float(time_s), frame
            target = Fraction(int(time_s * fps) + 1, fps)


class Encoder:
    def __init__(self, device):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )
        self.device = device
        try:
            self.processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
            self.model = CLIPModel.from_pretrained(MODEL, revision=REVISION).eval().to(device)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Unable to load {MODEL}@{REVISION}. Check network access or cache "
                "the pinned processor and weights before running offline."
            ) from exc

    def synchronize(self):
        import torch
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()

    def _encode(self, method, inputs):
        import torch

        with torch.inference_mode():
            features = method(**inputs.to(self.device))
            return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()

    def images(self, images):
        # Preserve the edges of wide surveillance views. Padding approximates CLIP's RGB mean.
        size = self.model.config.vision_config.image_size
        squares = [ImageOps.pad(im, (size, size), Image.Resampling.BICUBIC,
                                color=(123, 117, 104)) for im in images]
        inputs = self.processor(images=squares, do_resize=False, do_center_crop=False,
                                return_tensors="pt")
        return self._encode(self.model.get_image_features, inputs)

    def texts(self, texts):
        inputs = self.processor(text=texts, padding=True, truncation=True,
                                max_length=self.model.config.text_config.max_position_embeddings,
                                return_tensors="pt")
        return self._encode(self.model.get_text_features, inputs)

    def text(self, text):
        return self.texts([text])[0]


def tile_boxes(width, height):
    """Six overlapping views in row-major order. Put three along the longer edge."""
    def spans(size, count):
        # Edge-aligned views, including both sides even for odd pixel dimensions.
        length = min(size, max(1, round(size * (0.40 if count == 3 else 0.64))))
        for i in range(count):
            start = round(i * (size - length) / (count - 1))
            yield start, start + length

    cols, rows = (3, 2) if width >= height else (2, 3)
    return [(x0, y0, x1, y1) for y0, y1 in spans(height, rows)
            for x0, x1 in spans(width, cols)]


@dataclass
class Index:
    ids: np.ndarray
    times: np.ndarray
    vectors: np.ndarray
    fps: int
    tiles: np.ndarray | None = None
    boxes: np.ndarray | None = None  # Pixel bounds for motion-based proposals only.

    # Concatenated preview JPEGs. No raw footage or object arrays in the index.
    previews: np.ndarray | None = None
    offsets: np.ndarray | None = None

    def preview(self, row):
        if self.previews is None or self.offsets is None:
            raise ValueError("Rebuild with 'main.py index' for verification or use --no-rejection.")
        start, stop = self.offsets[row:row + 2]
        with Image.open(BytesIO(self.previews[start:stop])) as image:
            return image.convert("RGB")

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "frames.npz"
        extra = {} if self.tiles is None else {"tiles": self.tiles}
        if self.boxes is not None:
            extra["boxes"] = self.boxes
        if self.previews is not None:
            extra.update(previews=self.previews, offsets=self.offsets)
        np.savez(path, ids=self.ids, times=self.times, vectors=self.vectors,
                 fps=self.fps, model=MODEL, revision=REVISION, **extra)
        return path.stat().st_size

    @classmethod
    def load(cls, folder: Path):
        with np.load(folder / "frames.npz", allow_pickle=False) as data:
            if data["model"].item() != MODEL or data["revision"].item() != REVISION:
                raise ValueError("Index uses different weights. Rebuild it with this version.")
            return cls(data["ids"], data["times"], data["vectors"], int(data["fps"]),
                       data["tiles"] if "tiles" in data else None,
                       data["boxes"] if "boxes" in data else None,
                       data["previews"] if "previews" in data else None,
                       data["offsets"] if "offsets" in data else None)

    def scores(self, vector, detail=None):
        # Pool regions per frame before ranking. All context and detail must share a timestamp.
        full = self.vectors @ vector
        if self.tiles is None:
            return full
        if detail is not None:
            return 0.25 * full + 0.75 * (self.tiles @ detail).max(axis=1)
        local = (self.tiles @ vector).max(axis=1)
        return 0.5 * full + 0.5 * local

    def best(self, query_id, vector, detail=None):
        scores = self.scores(vector, detail)
        i = int(np.argmax(scores))
        return self.answer(query_id, i, scores[i])

    def answer(self, query_id, i, score):
        return {"id": query_id, "status": "FOUND", "video_id": str(self.ids[i]),
                "time_s": round(float(self.times[i]), 6), "score": round(float(score), 6)}


def build_index(folder, encoder, fps=2, batch_size=16, views="motion"):
    if views not in {"full", "grid", "motion"}:
        raise ValueError("Unknown view type")
    boxes = []
    previews, offsets = BytesIO(), [0]
    ids, times, batch, features, regions = [], [], [], [], []

    def flush():
        features.append(encoder.images(batch))
        if views != "full":
            # Never pass more than batch_size images to the encoder, even for tiles.
            crops = []
            for image, bounds in zip(batch, boxes[-len(batch):], strict=True):
                for box in bounds:
                    crops.append(image.crop(box))
                    if len(crops) == batch_size:
                        regions.append(encoder.images(crops))
                        crops.clear()
            if crops:
                regions.append(encoder.images(crops))
        batch.clear()

    for path in videos_in(folder):
        proposer = MovingRegions(fps) if views == "motion" else None
        for time_s, frame in sample(decoded_frames(path), fps):
            ids.append(path.stem)
            times.append(time_s)
            image = frame.to_image()
            preview = ImageOps.contain(image, (768, 768), Image.Resampling.BILINEAR)
            preview.save(previews, format="JPEG", quality=90)
            offsets.append(previews.tell())
            batch.append(image)
            if proposer is not None:
                boxes.append(proposer.boxes(image))
            elif views == "grid":
                boxes.append(tile_boxes(*image.size))
            if len(batch) == batch_size:
                flush()
    if batch:
        flush()
    vectors = np.concatenate(features)
    tiles = np.concatenate(regions).reshape(len(ids), -1, vectors.shape[1]) if regions else None
    bounds = np.asarray(boxes, dtype=np.int32) if views == "motion" else None
    return Index(np.array(ids), np.array(times), vectors, fps, tiles, bounds,
                 np.frombuffer(previews.getvalue(), dtype=np.uint8), np.asarray(offsets))
