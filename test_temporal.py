"""Order and timestamp tests using synthetic features, no model or media needed."""
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evaluate import hit
from main import search
from retrieval import Index, decoded_frames
from temporal import Order, episode, parse_order


class ToyText:
    def text(self, text):
        return np.eye(4)[{"cat": 0, "train": 1, "van": 2}[text]]


def toy_clip(tokens):
    # 0 = cat, 1 = train, 2 = van, 3 = background
    return Index(np.repeat("clip", len(tokens)), np.arange(len(tokens), dtype=float),
                 np.eye(4)[tokens], fps=1)


def find(index, text):
    query = {"id": "example", "text": text}
    trace = []
    with patch("av.open", side_effect=AssertionError("search opened video")):
        answers, _ = search(index, [query], ToyText(), trace=trace)
    return answers[0], trace[0]


class TemporalTests(unittest.TestCase):
    def test_prefix_and_suffix(self):
        expected = Order("cat", "after", ("train", "van"), True)
        self.assertEqual(parse_order("cat after the train and van are gone."), expected)
        self.assertEqual(parse_order("Once the train and van leave, cat"), expected)
        self.assertEqual(parse_order("Before the train passes, cat").relation, "before")
        self.assertIsNone(parse_order("a cat in the afternoon"))
        self.assertIsNone(parse_order("a train seen once"))
        self.assertIsNone(parse_order("after the rain"))

    def test_swapping_word_or_shifting_clip_changes_result(self):
        for shift in (0, 7):
            index = toy_clip([3] * shift + [0, 3, 1, 1, 3, 0, 3])
            before, _ = find(index, "cat before train")
            after, _ = find(index, "cat after train")
            self.assertEqual(before["time_s"], shift)
            self.assertEqual(after["time_s"], shift + 5)

    def test_both_references_must_have_passed(self):
        index = toy_clip([0, 1, 3, 0, 2, 0, 3, 0])
        answer, trace = find(index, "cat after the train and van are gone")
        self.assertFalse(trace["fallback"])
        self.assertEqual(trace["eligible_s"], [7, 7])
        self.assertEqual(answer["time_s"], 7)
        self.assertEqual(find(index, "cat after the van and train are gone")[0], answer)

    def test_do_not_combine_different_videos(self):
        index = toy_clip([1, 3, 0, 2, 3, 0])
        index.ids = np.repeat(["one", "two"], 3)
        index.times = np.tile(np.arange(3), 2)
        _, trace = find(index, "cat after train and van")
        self.assertTrue(trace["fallback"])
        self.assertEqual(trace["events"], [])

    def test_eligible_clip_wins_over_clip_without_reference(self):
        index = toy_clip([0, 0, 3, 1, 3, 0])
        index.ids = np.repeat(["one", "two"], 3)
        index.times = np.tile(np.arange(3), 2)
        self.assertEqual(find(index, "cat after train")[0]["video_id"], "two")

    def test_reference_dropouts_and_separate_events(self):
        curve = np.array([0, .8, .1, 1, 0, 0, 0, 0, .6, 0])
        event = episode(np.arange(len(curve)), curve, 1)
        self.assertEqual((event["start_s"], event["end_s"]), (1, 3))
        self.assertIsNone(episode(np.arange(6), np.ones(6), 2))

    def test_nonzero_video_origin_and_missing_start_time(self):
        base = Fraction(1, 1000)
        frames = [SimpleNamespace(pts=pts, time_base=base) for pts in (1010, 1520)]
        for start, expected in [(1000, [.01, .52]), (None, [0, .51])]:
            with patch("av.open") as opened:
                media = opened.return_value.__enter__.return_value
                media.streams.video = [SimpleNamespace(start_time=start, time_base=base)]
                media.decode.return_value = frames
                times = [float(t) for t, _ in decoded_frames(Path("clip.mp4"))]
                self.assertEqual(times, expected)

    def test_evaluation_bounds_and_video(self):
        label = {"video": "A", "windows": [[1, 3], [5, 6]]}
        self.assertTrue(hit(label, {"video_id": "A", "time_s": 5}))
        self.assertFalse(hit(label, {"video_id": "A", "time_s": 3}))
        self.assertFalse(hit(label, {"video_id": "B", "time_s": 1}))


if __name__ == "__main__":
    unittest.main()
