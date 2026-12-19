"""Language and geometry checks with synthetic data only."""

import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from interactions import (
    InteractionReview,
    agrees,
    check_depiction,
    depiction,
    parse_interaction,
    plural_item,
)
from relations import Evidence, Plan, approaching, diverse_rows
from test_relations import clip
from verification import credible_interval


class SearchControls(unittest.TestCase):
    def test_separate_clips_can_share_a_timestamp(self):
        data = clip(6)
        data.ids[3:] = "second"
        data.times[3:] = data.times[:3]
        first = np.array([9, 8, 7, 1, 0, 0.0])
        second = np.array([0, 0, 0, 9, 8, 7.0])
        self.assertEqual(diverse_rows(data, [first, second]), [0, 3, 2, 5])

    def test_actor_alone_cannot_change_the_scene(self):
        data = clip(6)
        data.ids[3:] = "other"
        review = Evidence(
            data,
            Mock(),
            512,
            Plan("motion", direction=-1),
            "Find the guard walking left across the library.",
        )
        encoder = Mock()
        encoder.text.return_value = np.array([0, 0, 1, 5, 0, 0.0])
        rows = review.candidates(np.array([1, 0, 0, -np.inf, -np.inf, -np.inf]), encoder)
        self.assertEqual(rows, [0, 2])
        encoder.text.assert_called_once_with("guard")

    def test_approach_needs_distance_and_compatible_depth(self):
        shelf = (60, 40, 90, 60)
        old = (10, 10, 20, 50)
        self.assertTrue(approaching(old, (25, 10, 35, 50), shelf, 1))
        self.assertFalse(approaching(old, (71, 10, 81, 50), shelf, 1))
        self.assertFalse(approaching(old, (25, 5, 35, 15), shelf, 1))
        self.assertFalse(approaching(old, (1, 10, 11, 50), shelf, 1))

    def test_small_approach_requires_continued_movement(self):
        review = Evidence(
            clip(5), Mock(), 512, Plan("motion", anchor="gate", direction=1), "A walker"
        )
        review.boxes = lambda *_: [(60, 40, 90, 65)]
        for last, valid in [(16, False), (22, True)]:
            position = {0: 10, 2: 16, 4: last}
            review.actors = lambda i, pos=position: [(pos[i], 10, pos[i] + 10, 50)]
            self.assertEqual(bool(review.motion(2)), valid)

    def test_order_cannot_borrow_a_peak_from_another_clip(self):
        ids = np.array(list("aaaabb"))
        target = np.array([0.1, 0.11, 0.2, 0.1, 0.8, 0.83])
        mask = np.array([0.3, 0.2, -np.inf, -np.inf, 0.1, 0.1])
        self.assertFalse(credible_interval(ids, mask, target))
        self.assertTrue(credible_interval(ids, mask, target[[2, 1, 0, 3, 4, 5]]))
        self.assertTrue(credible_interval(ids, mask, np.ones(6)))
        self.assertFalse(credible_interval(ids, np.full(6, -np.inf), target))

    def test_art_versus_physical_subject(self):
        self.assertIsNone(depiction("A sailboat in the harbour"))
        self.assertEqual(
            depiction("A drawing of a sailboat above a shelf."), ("drawing", "sailboat")
        )
        self.assertTrue(agrees((0, 0, 20, 20), (1, 1, 21, 21)))
        self.assertFalse(agrees((0, 0, 20, 20), (10, 10, 30, 30)))
        self.assertFalse(agrees((0, 0, 20, 20), (1, 1, 2, 2)))

    def test_art_needs_two_different_labels_and_specific_content(self):
        detector, encoder = Mock(), Mock()
        encoder.texts.return_value = np.eye(4)
        groups = {k: [] for k in ("drawing", "wall art", "poster", "painting", "sign", "sailboat")}
        region = ((1, 10, 40, 50), 0.8)
        groups["drawing"] = [region, region]
        detector.proposals.return_value = groups
        for second, margin, accepted in [
            (False, 0.1, False),
            (True, -0.1, False),
            (True, 0.1, True),
        ]:
            groups["poster"] = [region] if second else []
            encoder.images.return_value = np.array([[margin, 0, margin, 0]])
            result = check_depiction(
                clip(), np.arange(3), ("drawing", "sailboat"), encoder, detector, "example", []
            )
            self.assertEqual(result["status"] == "FOUND", accepted)

    def test_reach_and_regular_plurals(self):
        query = parse_interaction("A visitor reaches over a wooden railing near the exit.")
        self.assertEqual((query.kind, query.anchor), ("reach", "railing"))
        self.assertIsNone(parse_interaction("Someone reaches the station."))
        self.assertTrue(plural_item("books"))
        self.assertFalse(plural_item("glass"))
        self.assertFalse(plural_item("cactus"))

    def test_local_change_needs_contiguous_times_and_a_peak(self):
        data = clip(7)
        text = "Hand-off over a counter."
        review = InteractionReview(data, Mock(), 512, text, parse_interaction(text))
        review.detector.proposals.return_value = {"counter": [((10, 40, 70, 70), 0.9)]}
        data.preview = lambda i: Image.new("RGB", (96, 96), "white" if i == 3 else "black")
        scores = np.ones(7)
        self.assertEqual(
            np.flatnonzero(np.isfinite(review.activity([0, 1], scores)[0])).tolist(), [3]
        )
        scores[4] = -np.inf
        self.assertFalse(np.isfinite(review.activity([0, 1], scores)[0]).any())

    def test_wearable_must_belong_to_a_participant(self):
        text = "An exchange across a desk between a driver wearing goggles and a worker."
        review = InteractionReview(clip(), Mock(), 512, text, parse_interaction(text))
        review.detector.proposals.return_value = {"goggles": [((60, 20, 80, 30), 0.8)]}
        self.assertFalse(review.worn_item(1, [(20, 10, 40, 85)]))
        self.assertTrue(review.worn_item(1, [(50, 10, 85, 85)]))


if __name__ == "__main__":
    unittest.main()
