"""Generic parser and verification controls. Parser integration uses cached English data."""
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from competition import LabelBank
from grounding import Subject, extract_subject, object_required
from verification import SAFE, FAST, route, shortlist


class ObjectChecks(unittest.TestCase):
    def test_concrete_subject_cannot_pass_on_prominence(self):
        item = dict(gap=0, prominence=9, neighbor_supported=True, object_required=True)
        self.assertEqual(route(item, (), FAST), "pass")
        self.assertEqual(route(item, (), SAFE), "verify")
        self.assertEqual(route(dict(item, object_required=False), (), SAFE), "pass")
        self.assertEqual(route(dict(item, object_required=False), ("blue",), SAFE), "verify")
        self.assertIsNone(shortlist([item], (), SAFE, lambda _: [])[0])

    def test_preserve_budget_for_good_subject_evidence(self):
        items = [dict(neighbor_supported=True, gap=g, object_required=True)
                 for g in (.052, .055, .012, .031, .016)]
        detector = Mock(side_effect=[[], [dict(confidence=.8)]])
        best, trace = shortlist(items, (), SAFE, detector)
        self.assertEqual(best, 3)
        self.assertEqual([c.args[0] for c in detector.call_args_list], [2, 3])
        self.assertFalse(trace[0]["checked"])

    def test_ambiguous_label_fails_and_next_candidate_can_win(self):
        items = [dict(neighbor_supported=True, gap=.015, object_required=True)] * 2
        def detect(i):
            return [dict(confidence=.37, competition=dict(margin=[.005, .055][i]))]
        best, trace = shortlist(items, (), SAFE, detect)
        self.assertEqual(best, 1)
        self.assertEqual(trace[0]["reason"], "ambiguous label")

    def test_lead_replay_keeps_allocated_budget(self):
        from object_study import replay_lead
        entry = dict(gap=.01, neighbor_supported=True, object_required=True,
                     time=1, score=.4, video="clip")
        trace = [dict(id="example", subject={"colors": []}, candidates=[
            dict(entry, checked=False, reason="outside verification budget", boxes=[]),
            dict(entry, checked=True, reason="pass", boxes=[dict(confidence=.7)])])]
        results, calls = replay_lead(trace, .01)
        self.assertEqual(calls, 1)
        self.assertEqual(results[0]["status"], "FOUND")

    def test_bank_uses_only_the_proposed_box(self):
        from unittest.mock import patch
        bank = LabelBank.__new__(LabelBank)
        bank.labels = ["spoon", "knife"]
        bank.vectors = np.eye(2)
        bank.encoder = Mock()
        bank.encoder.images.return_value = np.array([[0., 1.]])
        with patch("competition.broader_terms", return_value={"spoon"}):
            outcome = bank.compare(Image.new("RGB", (60, 40)), [5, 7, 20, 30],
                                   "spoon", np.array([1., 0.]))
        self.assertEqual(outcome["rival"], "knife")
        self.assertEqual(outcome["margin"], -1.)
        self.assertEqual(bank.encoder.images.call_args.args[0][0].size, (15, 23))


class EnglishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nltk.corpus import wordnet
        from nltk.tag import PerceptronTagger
        try:
            cls.pos = PerceptronTagger()
            wordnet.ensure_loaded()
        except LookupError:
            raise unittest.SkipTest("Cache the English POS tagger and WordNet for integration tests")

    def test_head_and_compound_phrases(self):
        for text, noun, colors in [
            ("a blue denim jacket", "jacket", ("blue",)),
            ("a black leather bag", "bag", ("black",)),
            ("a wooden folding chair", "folding chair", ()),
            ("a school bus", "school bus", ()),
            ("a person pushing a shopping cart", "shopping cart", ()),
            ("a person wearing a red knit hat sitting in a room", "hat", ("red",)),
            ("a row of books on a shelf", "books", ()),
        ]:
            with self.subTest(text=text):
                got = extract_subject(text, self.pos)
                self.assertEqual((got.noun, got.colors), (noun, colors))

    def test_unknown_noun_requires_a_box(self):
        self.assertTrue(object_required(Subject("unfamiliarword")))
        self.assertTrue(object_required(Subject("balloon", action=True)))
        self.assertFalse(object_required(Subject("area")))
