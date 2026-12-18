"""Offline tests. Use tiny synthetic clips so no assessment footage is needed."""
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

from contact_sheet import fetch_frames
from main import read_queries, search
from retrieval import Index, build_index, sample, target_clause


class ColorEncoder:
    """Two-dimensional stand-in making index and ranking errors observable."""
    def images(self, images):
        means = np.array([np.asarray(im).mean((0, 1))[[0, 2]] for im in images])
        return means / np.linalg.norm(means, axis=1, keepdims=True)

    def text(self, text):
        return np.array([1, 0] if text == "red" else [0, 1])


def write_clip(path, color):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for _ in range(4):
            pixels = np.full((32, 32, 3), color, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class RetrievalTests(unittest.TestCase):
    def test_irregular_sampling_does_not_invent_frames_or_drift(self):
        frames = [(Fraction(ms, 1000), ms) for ms in [0, 499, 510, 999, 1002, 2730, 3000]]
        rows = list(sample(frames, 2))
        self.assertEqual(rows, [(0, 0), (.51, 510), (1.002, 1002), (2.73, 2730), (3, 3000)])

    def test_grid_at_fractional_frame_rate(self):
        frames = [(Fraction(n * 1001, 30000), n) for n in range(60)]
        self.assertEqual([n for _, n in sample(frames, 2)], [0, 15, 30, 45])

    def test_search_without_source_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "another folder"
            clips.mkdir()
            write_clip(clips / "west.MP4", [255, 0, 0])
            write_clip(clips / "east.mp4", [0, 0, 255])
            enc = ColorEncoder()
            index = build_index(clips, enc, fps=2, batch_size=3, views="full")
            self.assertEqual(index.times.tolist(), [0, 0.5, 0, 0.5])
            self.assertEqual(index.ids.tolist(), ["east", "east", "west", "west"])
            index.save(root / "saved")
            moved = clips.rename(root / "moved")
            queries = [{"id": "Z8", "text": "red"}, {"id": 8, "text": "blue"}]
            with patch("av.open", side_effect=AssertionError("search reread the videos")):
                results, _ = search(Index.load(root / "saved"), queries, enc)
            self.assertEqual([r["id"] for r in results], ["Z8", 8])
            self.assertEqual([r["video_id"] for r in results], ["west", "east"])
            self.assertTrue(all(r["status"] == "FOUND" and r["score"] > 0.99 for r in results))
            self.assertEqual(set(fetch_frames(moved, results)), {("west", 0), ("east", 0)})

    def test_query_variants(self):
        self.assertEqual(target_clause("a cat after the door opens"), "a cat")
        self.assertEqual(target_clause("BEFORE the door opens, a cat"), "a cat")
        self.assertEqual(target_clause("the afternoon train"), "the afternoon train")
        self.assertEqual(target_clause("after dawn"), "after dawn")

    def test_empty_folder_and_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                build_index(Path(tmp), ColorEncoder())
            path = Path(tmp) / "new.json"
            path.write_text(json.dumps([{"id": 1, "text": "  "}]))
            with self.assertRaises(ValueError):
                read_queries(path)
            self.assertEqual(search(None, [], ColorEncoder()), ([], []))

    def test_index_weights_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = Index(np.array(["example"]), np.zeros(1), np.ones((1, 1)), 2)
            index.save(Path(tmp))
            with patch("retrieval.REVISION", "other"), self.assertRaises(ValueError):
                Index.load(Path(tmp))


if __name__ == "__main__":
    unittest.main()
