"""No network or assessment data needed for the overlay checks."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from localize import describe, run, select
from markers import load_markers, marked, marker


class Locations(unittest.TestCase):
    def test_temporal_target_only(self):
        pos = Mock()
        pos.tag.return_value = [("a", "DT"), ("puppy", "NN")]
        caption, noun, *_ = describe("Show a puppy after a truck passes.", pos)
        self.assertEqual((caption, noun), ("puppy", "puppy"))

    def test_compound_group_label(self):
        with patch("localize.extract_subject", return_value=Mock(noun="folding chairs", colors=())):
            _, noun, group, *_ = describe("Show rows of folding chairs.", Mock())
        self.assertEqual(noun, "folding chairs")
        self.assertTrue(group)

    def test_clothing_changes_which_actor_is_marked(self):
        people = [([0, 0, 25, 60], .55), ([70, 0, 95, 60], .45)]
        detect = {"person": people, "violet": [([74, 12, 90, 34], .7)]}.get
        image = Image.new("RGB", (100, 60))
        self.assertEqual(select(image, detect, "person")[0]["box"], people[0][0])
        self.assertEqual(select(image, detect, "person", shade="violet")[0]["box"], people[1][0])

    def test_group_omits_duplicate_box(self):
        proposals = [([5, 5, 20, 30], .7), ([4, 4, 21, 31], .6), ([51, 5, 62, 30], .55)]
        boxes = select(Image.new("RGB", (100, 60)), lambda _: proposals, "bottles", group=True)
        self.assertEqual(len(boxes), 2)

    def test_no_locations_for_rejected_questions(self):
        index = Mock(ids=[], times=[])
        out = run(index, [dict(id=12, text="airplane")], [dict(id=12, status="NOT_FOUND")],
                  None, None)
        self.assertEqual(out["locations"][0]["boxes"], [])
        index.preview.assert_not_called()

    def test_same_timestamp_can_have_two_different_overlays(self):
        original = Image.new("RGB", (680, 383))
        record = dict(size=[340, 192], kind="subject", label="book",
                      boxes=[dict(box=[110, 60, 120, 80])])
        view = marked(original, record)
        self.assertIsNone(original.getbbox())
        self.assertIsNotNone(view.getbbox())
        self.assertEqual(view.getpixel((230, 145)), (0, 0, 0))
        self.assertIsNone(marker(None, original.size).getbbox())
        record["boxes"][0]["box"] = [260, 50, 280, 70]
        other = marked(original, record)
        self.assertGreater(other.getbbox()[0], view.getbbox()[2])

    def test_stale_markers_are_rejected(self):
        q = dict(id="new", text="a bird")
        answer = dict(id="new", status="FOUND", video_id="different", time_s=7)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "positions.json"
            p.write_text(json.dumps({"locations": [dict(query=q, answer=dict(answer, time_s=4))]}))
            with self.assertRaisesRegex(ValueError, "Rerun localize"):
                load_markers(p, [q], [answer])
