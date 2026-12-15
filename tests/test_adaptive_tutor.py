import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_tutor import grade_reference, recommend_level


class AdaptiveTutorTest(unittest.TestCase):
    def test_level_moves_only_after_five_actual_attempts(self):
        attempts = [{"skill": "vocabulary", "level": "B1", "matches_reference": True}] * 4
        self.assertEqual(recommend_level(attempts), "B1")
        self.assertEqual(recommend_level(attempts * 2), "B2")
        self.assertEqual(recommend_level([dict(item, matches_reference=False) for item in attempts] * 2), "A2")

    def test_reference_grading_does_not_claim_open_answer_is_wrong(self):
        self.assertTrue(grade_reference("schön", "SCHO\u0308N")["matches_reference"])
        result = grade_reference("schön", "hübsch")
        self.assertFalse(result["matches_reference"])
        self.assertIn("có thể hợp lệ", result["feedback"])


if __name__ == "__main__":
    unittest.main()
