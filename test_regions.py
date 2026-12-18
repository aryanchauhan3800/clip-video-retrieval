"""Offline checks for local detail, spatial coverage and frame alignment."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from main import search
from regions import MovingRegions, view_prompts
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

    def test_motion_crop_follows_changed_patch_instead_of_static_distractor(self):
        background = Image.new("RGB", (960, 540))
        background.paste("white", (45, 30, 260, 460))
        for x in (335, 825):
            regions = MovingRegions(fps=2)
            regions.boxes(background)
            current = background.copy()
            current.paste("white", (x-20, 360, x+20, 420))
            left, top, right, bottom = regions.boxes(current)[0]
            self.assertTrue(left <= x-20 and right >= x+20)
            self.assertTrue(top <= 360 and bottom >= 420)
            self.assertFalse(left <= 150 <= right)

    def test_motion_retrieval_keeps_the_frame_of_local_evidence(self):
        full = np.array([[.8, .6, 0], [.6, .8, 0]])
        tiles = np.array([[[.6, .8, 0], [0, 1, 0]], [[0, 1, 0], [.8, .6, 0]]])
        index = Index(np.array(["one", "two"]), np.array([1., 4.]), full, 2,
                      tiles, np.zeros((2, 2, 4), dtype=int))
        with patch("av.open", side_effect=AssertionError("read video during search")):
            result = search(index, [{"id": "new", "text": "Show a gesture."}], MockEncoder())[0][0]
        self.assertEqual((result["video_id"], result["time_s"], result["score"]), ("two", 4., .75))
        self.assertEqual(view_prompts("Show a gesture."), ("a surveillance image of a gesture.",
                                                            "a video of a gesture."))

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
                yield t, SimpleNamespace(to_image=image.copy)

        with tempfile.TemporaryDirectory() as tmp, patch("retrieval.decoded_frames", fake_frames):
            folder = Path(tmp)
            (folder / "a.mp4").touch()
            (folder / "b.mp4").touch()
            for views, count in [("grid", 6), ("motion", 2), ("full", 0)]:
                built = build_index(folder, MockEncoder(), batch_size=4, views=views)
                built.save(folder)
                loaded = Index.load(folder)
                self.assertEqual(loaded.ids.tolist(), ["a"] * 3 + ["b"] * 3)
                if views == "motion":
                    np.testing.assert_array_equal(loaded.boxes, built.boxes)
                    np.testing.assert_array_equal(loaded.boxes[0], loaded.boxes[3])
                else:
                    self.assertIsNone(loaded.boxes)
                if count:
                    np.testing.assert_array_equal(
                        loaded.tiles, np.repeat(loaded.vectors[:, None, :], count, axis=1))
                else:
                    self.assertIsNone(loaded.tiles)


if __name__ == "__main__":
    unittest.main()
