"""Synthetic geometry, language and ordering controls. No model downloads."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from interactions import (
    Interaction,
    InteractionReview,
    contact,
    contrast,
    facing,
    parse_interaction,
    scene_only,
    separation,
    supported_by,
)
from retrieval import Index


def sample():
    data = Index(np.repeat("other", 3), np.arange(3, dtype=float), np.eye(3), 1)
    data.preview = lambda i: Image.new("RGB", (300, 200), "white")
    return data


class Controls(unittest.TestCase):
    def test_new_objects_and_locations(self):
        for text in [
            "A blue mug is resting on a wood shelf.",
            "Locate a blue mug placed on top of the wood shelf by the door.",
        ]:
            self.assertEqual(
                parse_interaction(text),
                Interaction("support", "shelf", "mug", "blue mug", "wood shelf"),
            )
        self.assertEqual(
            parse_interaction("Two workers exchanging papers over a counter.").anchor,
            "counter",
        )
        self.assertEqual(
            parse_interaction("Hand-off across a barrier between two runners.").anchor,
            "barrier",
        )

    def test_ordinary_actions_keep_their_own_route(self):
        for text in (
            "Someone sitting on a wall.",
            "A cyclist passing across an intersection.",
            "A dog lying beside a bike.",
            "A book on a desk.",
            "A bottle placed on a shelf after the delivery.",
            "An exchange rate display.",
        ):
            self.assertIsNone(parse_interaction(text))

    def test_neutral_removes_the_relation(self):
        tagger = Mock()
        tagger.tag.return_value = [
            ("a", "DT"),
            ("hat", "NN"),
            ("rests", "VBZ"),
            ("on", "IN"),
            ("a", "DT"),
            ("desk", "NN"),
        ]
        with patch("interactions.lexicon") as wn:
            wn.return_value.synsets.return_value = []
            self.assertEqual(
                scene_only("A hat rests on a desk.", tagger), "a hat and a desk"
            )

    def test_contrast_is_per_region(self):
        idx = sample()
        idx.tiles = np.array([[[1.0, 0, 0], [0, 1.0, 0]]] * 3)
        vec = Mock()
        vec.texts.return_value = np.array(
            [[0.0, 0, 1], [1.0, 0, 0], [0, 0, 1], [0, 1.0, 0]]
        )
        np.testing.assert_allclose(
            contrast(idx, "cap on rack", "cap and rack", vec), [1.5, 1.5, 1.75]
        )

    def test_support_needs_alignment_and_height(self):
        stand = (60, 100, 180, 150)
        self.assertTrue(supported_by((90, 70, 130, 105), stand))
        self.assertFalse(supported_by((90, 180, 130, 220), stand))
        self.assertFalse(supported_by((5, 70, 45, 105), stand))
        self.assertFalse(supported_by((90, 20, 130, 45), stand))

    def test_stationary_check_rejects_occlusion_and_clip_edge(self):
        data = sample()
        review = InteractionReview(
            data,
            Mock(),
            512,
            "cup placed on a desk",
            Interaction("support", "desk", "cup", "cup", "desk"),
        )
        review.detector.proposals.return_value = {
            "desk": [((30, 80, 140, 156), 0.9)],
            "cup": [((60, 50, 90, 101), 0.85)],
        }
        self.assertEqual(len(list(review.placement(1))), 1)
        self.assertFalse(list(review.placement(0)))
        data.preview = lambda i: Image.new(
            "RGB", (300, 200), "black" if i == 2 else "white"
        )
        self.assertFalse(list(review.placement(1)))
        data.ids[2] = "xx"
        self.assertIsNone(review.neighbors(1)[1])

    def test_placement_checks_attributes_on_the_same_crop(self):
        review = InteractionReview(
            sample(),
            Mock(),
            512,
            "striped cup on shelf",
            Interaction("support", "shelf", "cup", "striped cup", "shelf"),
        )
        review.placement = Mock(
            return_value=[((30, 10, 60, 50), (20, 50, 120, 90), 0.9, 0.8, [0, 0])]
        )
        encoder = Mock()
        encoder.texts.return_value = np.eye(2)
        for scores, accepted in (
            ([0.3, 0.2], True),
            ([0.2, 0.3], False),
            ([0.2, 0.2], False),
        ):
            encoder.images.return_value = np.array([scores])
            self.assertEqual(1 in review.supports([1], encoder), accepted)
        encoder.texts.assert_called_with(
            ["a photo of a striped cup.", "a photo of a cup."]
        )
        review.spec = Interaction("support", "shelf", "cup", "cup", "shelf")
        encoder.texts.return_value = np.eye(2)[:1]
        self.assertIsNone(review.supports([1], encoder)[1]["noun_only"])

    def test_nonmeeting_and_bystanders(self):
        first, second = (20, 25, 155, 190), (149, 30, 272, 190)
        surface = (100, 100, 200, 200)
        self.assertFalse(list(facing([first, (45, 55, 66, 95)], surface)))
        self.assertFalse(contact((first, second), [(30, 90, 42, 100)], surface))
        self.assertFalse(contact((first, second), [(145, 20, 156, 32)], surface))
        self.assertIsNone(separation((first, second), [((0, 0, 20, 35), second)]))

    def test_contact_prefers_shared_edge_over_a_bystander(self):
        people = ((15, 18, 159, 188), (153, 28, 275, 188))
        counter = (100, 100, 190, 200)
        background = (156, 60, 168, 72)
        nearer = (161, 80, 172, 91)
        meeting = (149, 95, 161, 105)
        self.assertIsNone(contact(people, [background], counter))
        for hands in ([background, nearer, meeting], [meeting, background, nearer]):
            self.assertEqual(contact(people, hands, counter), meeting)

    def test_a_hand_alone_or_stationary_contact_is_insufficient(self):
        review = InteractionReview(
            sample(),
            Mock(),
            512,
            "handoff over a desk",
            Interaction("exchange", "desk"),
        )
        pair = [(20, 25, 155, 190), (149, 30, 272, 190)]
        apart = [(20, 25, 110, 190), (190, 30, 272, 190)]
        hand = (144, 91, 156, 101)
        review.detector.proposals.return_value = {
            "desk": [((100, 100, 200, 200), 0.8)],
            "person": [(b, 0.8) for b in pair],
            "hand": [(hand, 0.7)],
        }
        for before, after, actual in (
            (apart, apart, True),
            (pair, pair, False),
            (pair, apart, False),
            ([], apart, False),
        ):
            review.zoom = lambda row, bounds, frames=(before, pair, after): (
                (300, 200),
                frames[row],
                [hand],
            )
            self.assertEqual(bool(review.meeting(1)), actual)
        review.zoom = lambda row, bounds: ((300, 200), [apart, pair, apart][row], [])
        self.assertFalse(review.meeting(1))


if __name__ == "__main__":
    unittest.main()
