"""The extra sets use inclusive sample endpoints, including the final preview."""

import unittest

from evaluate_generalization import grade, summarize


class ReviewWindows(unittest.TestCase):
    def test_both_ends_count_but_only_in_the_named_clip(self):
        label = {"id": "example", "windows": [[7, 8.5]], "video": "source"}
        answer = {"id": "example", "status": "FOUND", "video_id": "source"}
        for t in [7, 7.5, 8.5]:
            self.assertEqual(grade(label, dict(answer, time_s=t)), "in window")
        self.assertEqual(grade(label, dict(answer, time_s=9)), "outside window")
        self.assertEqual(grade(label, dict(answer, time_s=7, video_id="other")), "wrong video")
        with self.assertRaises(ValueError):
            grade(label, dict(answer, id="wrong", time_s=8))

    def test_rejections_and_misses_count_separately(self):
        reject = {"id": "example", "status": "NOT_FOUND"}
        accept = {"id": "example", "status": "FOUND", "video_id": "other", "time_s": 8}
        absent = {"id": "example", "video": None, "windows": []}
        grades = [
            grade(absent, reject),
            grade(absent, accept),
            grade(dict(absent, video="source"), reject),
        ]
        self.assertEqual(grades, ["correct rejection", "false match", "missed match"])
        self.assertEqual(summarize(grades), dict(timed_hits=0, correct_rejections=1, correct=1))


if __name__ == "__main__":
    unittest.main()
