"""Offline checks for local detail, spatial coverage and frame alignment."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from main import search
from retrieval import Index, build_index, tile_boxes


class MockEncoder:
    """Unit vectors on two axes, with a repeated third axis for unrelated content."""
    def text(self, text):
        return np.array([1., 0., 0.])

    def images(self, images):
        # Encode solid-color frames and fail if batching is lost for the crops.
        assert len(images) <= 4
        return np.asarray([im.getpixel((0, 0)) for im in images], dtype=np.float32) / 255


class RegionTests(unittest.TestCase):
    def test_local_evidence_can_rescue_an_action_from_a_scene_distractor(self):
        # The first frame looks similar globally. One small region of the second
        # frame contains stronger evidence. Five irrelevant tiles should not drown it out.
        full = np.array([[.8, .6, 0], [.6, .8, 0]])
        tiles = np.zeros((2, 6, 3))
        tiles[:, :, 2] = 1.
        tiles[1, 4] = [1., 0., 0.]
        index = Index(np.array(["lobby", "hall"]), np.array([2., 7.]), full, 2)
        query = [{"id": "x", "text": "a person bending over a bag"}]
        before = search(index, query, MockEncoder())[0][0]
        self.assertEqual(before["video_id"], "lobby")
        index.tiles = tiles
        after = search(index, query, MockEncoder())[0][0]
        self.assertEqual((after["video_id"], after["time_s"]), ("hall", 7.))
        self.assertAlmostEqual(after["score"], .8)

    def test_no_border_gaps(self):
        for w, h in [(101, 57), (57, 101), (85, 85)]:
            mask = np.zeros((h, w), dtype=int)
            boxes = tile_boxes(w, h)
            self.assertEqual(len(boxes), 6)
            for x0, y0, x1, y1 in boxes:
                self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)
                mask[y0:y1, x0:x1] += 1
            self.assertGreaterEqual(mask.min(), 1)
            self.assertGreater(mask.max(), 1)

    def test_batches_round_trip_with_and_without_tiles(self):
        def fake_frames(path):
            for t, color in enumerate(["red", "blue", "lime"]):
                image = Image.new("RGB", (35, 21), color)
                yield t, type("Frame", (), {"to_image": image.copy})()

        with tempfile.TemporaryDirectory() as tmp, patch("retrieval.decoded_frames", fake_frames):
            folder = Path(tmp)
            (folder / "a.mp4").touch()
            (folder / "b.mp4").touch()
            for tiled in [True, False]:
                built = build_index(folder, MockEncoder(), batch_size=4, use_tiles=tiled)
                built.save(folder)
                loaded = Index.load(folder)
                self.assertEqual(loaded.ids.tolist(), ["a"] * 3 + ["b"] * 3)
                if tiled:
                    np.testing.assert_array_equal(
                        loaded.tiles, np.repeat(loaded.vectors[:, None, :], 6, axis=1))
                else:
                    self.assertIsNone(loaded.tiles)


if __name__ == "__main__":
    unittest.main()
