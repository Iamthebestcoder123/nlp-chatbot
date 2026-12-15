"""The answer-matching function of Evaluation 2 and the threshold replay (no model needed)."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))

from eval_qa import decide, matches, normalize_answer, outcome


class TestNormalize(unittest.TestCase):
    def test_case_punctuation_articles(self):
        self.assertTrue(matches("Ottawa.", "ottawa"))
        self.assertTrue(matches("the Kenyan shilling", "kenyan shilling"))
        self.assertTrue(matches("People's Republic of China", "people 's republic of china"))
        self.assertTrue(matches("Kingdom of the Netherlands", "kingdom of netherlands"))

    def test_numbers(self):
        self.assertTrue(matches("1,306,784", "1306784"))
        self.assertTrue(matches("+1", "1"))
        self.assertFalse(matches("25.0 metres", "25 metres"))
        self.assertFalse(matches("1306785", "1306784"))

    def test_units(self):
        self.assertTrue(matches("652864 km2", "652864 square kilometres"))
        self.assertTrue(matches("51 m", "51 metres"))
        self.assertTrue(matches("2320 meters", "2320 metres"))

    def test_strict_multiword(self):
        self.assertFalse(matches("maltese", "maltese , english and maltese sign language"))
        self.assertFalse(matches("santa cruz de la sierra", "santa cruz"))
        self.assertFalse(matches("", ""))                   # an empty answer never matches
        self.assertEqual(normalize_answer("São Tomé"), ("são", "tomé"))

    def test_outcomes(self):
        yes = {"answer_in_corpus": "yes", "gold_answer": "ottawa"}
        no = {"answer_in_corpus": "no", "gold_answer": ""}
        self.assertEqual(outcome(yes, "ottawa"), "TP")
        self.assertEqual(outcome(yes, "toronto"), "FP")
        self.assertEqual(outcome(yes, None), "FN")
        self.assertEqual(outcome(no, "atlantis city"), "FP")
        self.assertEqual(outcome(no, None), "TN")

    def test_threshold_replay(self):
        """Forms are tried in order until one reaches the threshold (ChatBot.answer)."""
        forms = [{"score": -1.5, "answer": "a"}, {"score": -1.1, "answer": "b"}]
        row = {"outcome": "answered", "forms": json.dumps(forms)}
        self.assertEqual(decide(row, -1.0)[0], None)        # nothing reaches -1.0
        self.assertEqual(decide(row, -1.2)[0], "b")         # first form too low, second ok
        self.assertEqual(decide(row, -1.6)[0], "a")         # stops at the first form
        self.assertEqual(decide({"outcome": "oov_entity", "forms": "[]"}, -9)[0], None)


if __name__ == "__main__":
    unittest.main()
