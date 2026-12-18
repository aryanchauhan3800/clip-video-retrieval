"""Frame sampling, CLIP encoding and exact cosine search."""
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageOps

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
        self.processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
        self.model = CLIPModel.from_pretrained(MODEL, revision=REVISION).eval().to(device)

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

    def text(self, text):
        inputs = self.processor(text=[text], truncation=True,
                                max_length=self.model.config.text_config.max_position_embeddings,
                                return_tensors="pt")
        return self._encode(self.model.get_text_features, inputs)[0]


@dataclass
class Index:
    ids: np.ndarray
    times: np.ndarray
    vectors: np.ndarray
    fps: int

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "frames.npz"
        np.savez(path, ids=self.ids, times=self.times, vectors=self.vectors,
                 fps=self.fps, model=MODEL, revision=REVISION)
        return path.stat().st_size

    @classmethod
    def load(cls, folder: Path):
        with np.load(folder / "frames.npz", allow_pickle=False) as data:
            if data["model"].item() != MODEL or data["revision"].item() != REVISION:
                raise ValueError("Index uses different weights. Rebuild it with this version.")
            return cls(data["ids"], data["times"], data["vectors"], int(data["fps"]))

    def best(self, query_id, vector):
        scores = self.vectors @ vector
        i = int(np.argmax(scores))
        return self.answer(query_id, i, scores[i])

    def answer(self, query_id, i, score):
        return {"id": query_id, "status": "FOUND", "video_id": str(self.ids[i]),
                "time_s": round(float(self.times[i]), 6), "score": round(float(score), 6)}


def build_index(folder, encoder, fps=2, batch_size=16):
    ids, times, batch, features = [], [], [], []
    for path in videos_in(folder):
        for time_s, frame in sample(decoded_frames(path), fps):
            ids.append(path.stem)
            times.append(time_s)
            batch.append(frame.to_image())
            if len(batch) == batch_size:
                features.append(encoder.images(batch))
                batch.clear()
    if batch:
        features.append(encoder.images(batch))
    return Index(np.array(ids), np.array(times), np.concatenate(features), fps)
