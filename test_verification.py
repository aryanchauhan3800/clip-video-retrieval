"""Run with no external data, trained models or network."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from grounding import Subject, color_share, extract_subject
from main import search
from retrieval import Index, build_index
from test_retrieval import ColorEncoder, write_clip
from verification import FAST, Verifier, decide, subject_gaps, supported


class Checks(unittest.TestCase):
    def test_same_object_different_colors(self):
        red = Image.new("RGB", (12, 12), "red")
        self.assertEqual(color_share(red, ("blue",)), 0)
        self.assertEqual(color_share(red, ("violet", "red")), 1)
        self.assertEqual(color_share(red, ("white",)), 0)
        self.assertEqual(color_share(Image.new("RGB", (5, 5), "navy"), ("blue",), True), 1)

    def test_direct_object_of_action(self):
        pos = Mock()
        pos.tag.return_value = list(zip("a man carrying a bright blue suitcase".split(),
                                        "DT NN VBG DT JJ JJ NN".split()))
        self.assertEqual(extract_subject("Locate a man carrying a bright blue suitcase.", pos),
                         Subject("suitcase", ("blue",), True, True))

    def test_color_and_confidence_must_share_one_box(self):
        c = dict(gap=0., neighbor_supported=True,
                 boxes=[dict(confidence=.9, color_share=0.), dict(confidence=.01, color_share=.9)])
        self.assertEqual(decide(c, True), "color mismatch")
        c["boxes"][0]["color_share"] = .2
        self.assertEqual(decide(c, True), "pass")
        c["gap"] = .12
        c["boxes"][0]["confidence"] = .4
        self.assertEqual(decide(c, True), "weak subject match")

    def test_subject_peak_uses_full_and_local_views(self):
        index = Index(np.array(["x", "z"]), np.zeros(2), np.eye(2), 1,
                      tiles=np.array([[[0., 1.]], [[.8, .6]]]))
        np.testing.assert_allclose(subject_gaps(index, np.array([1., 0.])), [0., .2])

    def test_neighbor_does_not_cross_boundary(self):
        index = Index(np.array(["a"]*4+["b"]), np.array([0,1,2,3,3]), np.eye(5), 1)
        self.assertFalse(supported(index, np.array([.4, .4, 0., .8, .9]), 3))
        self.assertTrue(supported(index, np.array([.4, .4, .6, .8, .9]), 3))

    def test_roundtrip_without_footage_and_rejection_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            encoder = ColorEncoder()
            write_clip(path/"unfamiliar.mp4", [255, 0, 0])
            build_index(path, encoder, views="full").save(path)
            (path/"unfamiliar.mp4").unlink()
            index = Index.load(path)
            self.assertGreater(index.preview(1).getpixel((3, 3))[0], 200)
            engine = Verifier.__new__(Verifier)
            engine.tagger, engine.detector = Mock(), Mock()
            engine.tagger.tag.return_value = [("yellow", "JJ"), ("kite", "NN")]
            query = [{"text": "yellow kite", "id": 404}]
            empty = {"id": 404, "status": "NOT_FOUND"}
            good = [dict(confidence=.8, color_share=.7)]
            with patch("av.open", side_effect=AssertionError("search opened video")):
                engine.detector.boxes.return_value = []
                self.assertEqual(search(index, query, encoder, verifier=engine)[0], [empty])
                engine.detector.boxes.side_effect = [[], good]
                answer = search(index, query, encoder, verifier=engine)[0][0]
                self.assertEqual(answer, dict(id=404, status="FOUND", video_id="unfamiliar",
                                              time_s=.5, score=0.))

    def test_unresolved_order_returns_no_frame(self):
        engine = Verifier.__new__(Verifier)
        engine.rule = FAST
        engine.tagger = Mock()
        engine.tagger.tag.return_value = [("kite", "NN")]
        index = Index(np.array(["unknown"]*4), np.arange(4), np.ones((4, 2)), 1)
        order = {"text": "kite after a boat", "id": "renamed"}
        self.assertEqual(engine.search(index, order, ColorEncoder()),
                         dict(id="renamed", status="NOT_FOUND"))


class ReviewTests(unittest.TestCase):
    def test_control_uses_presence_and_retention_for_ties(self):
        from evaluate_stage3 import fit_cutoff
        self.assertEqual(fit_cutoff([.1, .5, .6, .9], [False, False, True, True]), .6)
        self.assertEqual(fit_cutoff([.2, .2], [False, True]), .2)

    def test_timing_and_rejection_are_distinct(self):
        from evaluate_stage3 import metrics
        present = {"video": "alpha", "windows": [[3, 4]]}
        missing = {"status": "NOT_FOUND"}
        wrong_time = {"status": "FOUND", "video_id": "alpha", "time_s": 4}
        score = metrics([present, present, {"video": None}], [wrong_time, missing, missing])
        self.assertEqual(score, dict(positive=2, absent=1, rejected_false=1,
                                     rejected_real=1, timed_hits=0, correct=1))


class BudgetTests(unittest.TestCase):
    @staticmethod
    def frame(gap=.03, prominence=0.):
        return dict(gap=gap, prominence=prominence, neighbor_supported=True)

    def test_routes_use_evidence(self):
        from verification import Rule, route
        self.assertEqual(route(self.frame(.01), (), Rule()), "pass")
        self.assertEqual(route(self.frame(.03, 2.), (), Rule()), "pass")
        self.assertEqual(route(self.frame(.03, 2.), ("yellow",), Rule()), "verify")
        self.assertEqual(route(self.frame(.03, 1.), (), Rule()), "verify")
        self.assertEqual(route(self.frame(.08, 3.), (), Rule()), "subject too far from peak")
        self.assertEqual(route(dict(self.frame(.01), neighbor_supported=False),
                               (), Rule()), "isolated action")

    def test_remaining_cheap_checks_still_run(self):
        from verification import Rule, shortlist
        detect = Mock(return_value=[])
        rows = [self.frame()]*3 + [self.frame(.01)]
        winner, trace = shortlist(rows, (), Rule(), detect)
        self.assertEqual(winner, 3)
        self.assertEqual(detect.call_count, 2)
        self.assertEqual(trace[2]["reason"], "outside verification budget")

    def test_diagnostic_does_not_change_decision(self):
        from verification import Rule, ORIGINAL, shortlist
        detect = lambda i: [] if i < 2 else [dict(confidence=.9, color_share=.3)]
        rows = [self.frame()]*5
        for collect in (False, True):
            winner, trace = shortlist(rows, ("red",), Rule(), detect, collect)
            self.assertIsNone(winner)
            self.assertEqual(sum(c["checked"] for c in trace), 2)
            self.assertEqual(bool(trace[2]["boxes"]), collect)
        self.assertEqual(shortlist(rows, ("red",), ORIGINAL, detect)[0], 2)

    def test_absent_weights_are_an_error(self):
        import sys
        from grounding import DETECTOR, WEIGHTS, Grounder
        stub = Mock()
        stub.AutoProcessor.from_pretrained.side_effect = OSError("offline")
        with patch.dict(sys.modules, {"transformers": stub, "torch": Mock()}):
            with self.assertRaisesRegex(RuntimeError, DETECTOR + "@" + WEIGHTS):
                Grounder("cuda")

    def test_constant_curve_needs_no_division(self):
        engine = Verifier.__new__(Verifier)
        engine.rule = FAST
        engine.tagger = Mock()
        engine.tagger.tag.return_value = [("flag", "NN")]
        index = Index(np.array(["other"]*3), np.arange(3), np.ones((3, 2)), 1)
        trace = []
        engine.search(index, {"id": 777, "text": "flag"}, ColorEncoder(), trace)
        self.assertEqual(trace[0]["z"], 0.)
