"""Small geometric and cache controls. No checkpoints or source media."""

import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from grounding import Grounder, Subject
from relations import Evidence, Plan, change, match, plan_for, same_side, top_spaced, transition
from retrieval import Index


def clip(n=3):
    data = Index(np.repeat("unseen", n), np.arange(n) / 2, np.eye(n), 2)
    data.preview = lambda i: Image.new("RGB", (96, 96), (i, i, i))
    return data


class Relations(unittest.TestCase):
    def test_swapping_left_and_right(self):
        box, ref = (5, 15, 23, 60), (41, 15, 79, 55)
        for side, sign in (("left", -1), ("right", 1)):
            q = plan_for("Locate a bicycle to the " + side + " of the blue truck near a building.")
            self.assertEqual(q, Plan("side", "bicycle", "blue truck", sign))
            self.assertEqual(same_side(box, ref, sign, True), sign < 0)
            self.assertEqual(same_side(ref, box, sign, True), sign > 0)
        self.assertFalse(same_side((1, 1, 4, 5), ref, -1, True))

    def test_different_words_and_entities(self):
        self.assertEqual(
            plan_for("Show a van passing in front of a building."), Plan("cross", "van", "building")
        )
        self.assertEqual(
            plan_for("Find someone walking right toward a counter."),
            Plan("motion", anchor="counter", direction=1),
        )
        self.assertEqual(plan_for("Show someone sitting down.").direction, -1)
        self.assertEqual(
            plan_for("A worker upright after crouching over a suitcase."),
            Plan("straighten", item="suitcase", direction=1),
        )
        self.assertIsNone(plan_for("Find the person who left the park."))
        self.assertIsNone(plan_for("A cat left of an entire group of dogs."))

    def test_reverse_and_stationary_controls(self):
        sit, mid, up = (10, 30, 35, 75), (10, 20, 35, 75), (10, 10, 35, 75)
        self.assertTrue(transition(sit, mid, up, 1))
        self.assertFalse(transition(up, mid, sit, 1))
        self.assertTrue(transition(up, mid, sit, -1))
        self.assertFalse(transition(up, up, up, 1))
        self.assertFalse(transition(sit, up, up, 1))
        self.assertEqual(change(sit, (12, 10, 32, 55)), 0)

    def test_disjoint_actors_and_large_scale_changes(self):
        self.assertIsNone(match((10, 10, 20, 30), [(60, 10, 70, 30)]))
        self.assertIsNone(match((10, 10, 20, 30), [(10, 24, 12, 30)]))

    def test_time_spacing_and_video_boundaries(self):
        idx = clip(6)
        idx.ids[3:] = "new"
        idx.times[3:] = [0, 0.5, 1]
        review = Evidence(idx, Mock(), 512, Plan("motion"), "a pedestrian")
        self.assertIsNone(review.offset(2, 0.5))
        self.assertEqual(review.offset(4, -0.5), 3)
        self.assertEqual(top_spaced(idx, np.arange(6)), [5, 2])
        self.assertEqual(top_spaced(idx, np.full(6, -np.inf)), [])
        idx.times[4] = 7
        self.assertIsNone(review.offset(3, 0.5))

    def test_motion_requires_matching_direction(self):
        review = Evidence(clip(), Mock(), 512, Plan("motion", direction=1), "a walker")
        review.actors = lambda row: [(10 + 10 * row, 10, 22 + 10 * row, 50)]
        self.assertTrue(review.motion(2))
        review.plan = Plan("motion", direction=-1)
        self.assertFalse(review.motion(2))

    def test_joint_frame_evidence(self):
        review = Evidence(
            clip(), Mock(), 512, Plan("cross", "van", "fence"), "a van passing in front of a fence"
        )
        review.boxes = lambda i, name, floor=0.3: [(32, 20, 52, 50)] if name == "fence" else []
        review.actors = lambda row: [(4 + 12 * row, 25, 48 + 12 * row, 70)]
        self.assertTrue(review.cross(2))
        review.actors = lambda row: [(27, 25, 59, 70)]
        self.assertFalse(review.cross(2))
        review.actors = lambda row: [(55 + 5 * row, 20, 85 + 5 * row, 75)]
        self.assertFalse(review.cross(2))

    def test_cache_uses_pixels_dimensions_and_labels(self):
        g = Grounder.__new__(Grounder)
        g._forward = Mock(return_value=((((0, 0, 1, 1), 0.8),),))
        g.set_cache_size(2)
        red = Image.new("RGB", (10, 20), "red")
        g.proposals(red, ["boat"])
        g.proposals(red.copy(), ["boat"])
        self.assertEqual(g._forward.call_count, 1)
        g.proposals(red, ["truck"])
        g.proposals(red.resize((20, 10)), ["truck"])
        g.proposals(Image.new("RGB", (20, 10), "blue"), ["truck"])
        self.assertEqual(g._forward.call_count, 4)
        self.assertEqual(g._infer.cache_info().currsize, 2)
        g.set_cache_size(0)
        g.proposals(red, ["boat"])
        g.proposals(red, ["boat"])
        self.assertEqual(g._forward.call_count, 6)

    def test_shared_proposals_do_not_copy_color_or_competition(self):
        g = Grounder.__new__(Grounder)
        g._forward = Mock(return_value=((((0, 0, 12, 12), 0.8),), ()))
        g.set_cache_size(4)
        im = Image.new("RGB", (12, 12), "red")
        first = g.boxes(im, Subject("apple", ("red",)))
        first[0]["competition"] = {"margin": -1}
        second = g.boxes(im, Subject("apple", ("green",)))
        self.assertEqual(g._forward.call_count, 1)
        self.assertEqual(first[0]["color_share"], 1)
        self.assertEqual(second[0]["color_share"], 0)
        self.assertNotIn("competition", second[0])
