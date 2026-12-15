"""Answer extraction on answers with spaces, commas and numbers. Each case records what
the first version (extract_v1) and the final extractor return, including where they
break; the design note discusses them."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))

from text import extract, extract_v1, type_ok

# continuation -> (extract_v1, extract)
CASES = {
    "ottawa .": ("ottawa", "ottawa"),
    "buenos aires .": ("buenos aires", "buenos aires"),                        # spaces
    "the canadian dollar .": ("canadian dollar", "canadian dollar"),
    "2204059 .": ("2204059", "2204059"),                                       # number
    "257.54 square kilometres .": ("257.54 square kilometres", "257.54 square kilometres"),
    "90 392 .": ("90 392", "90 392"),                                          # number with a space
    "english and french .": ("english", "english and french"),                # conjunction inside
    "bosnia and herzegovina .": ("bosnia", "bosnia and herzegovina"),
    "the kingdom of the netherlands .": ("kingdom", "kingdom of the netherlands"),  # preposition inside
    "a unitary presidential republic .": ("unitary presidential republic", "unitary presidential republic"),
    # comma: both cut, so a list answer loses its tail
    "maltese , english and maltese sign language .": ("maltese", "maltese"),
    # prose continuations (not fact-shaped): both fall back to the first rule
    "located in the north of the country , near the border with": ("located", "located"),
    "a city in the united states .": ("city", "city"),
    "ottawa , which is the fourth-largest city in the country .": ("ottawa", "ottawa"),
    # breaks: a name that contains a FACT_STOP word or punctuation
    "rio de janeiro .": ("rio de janeiro", "rio de janeiro"),
    "port of spain .": ("port", "port of spain"),
    "washington , d.c. .": ("washington", "washington"),                      # comma inside name
    "saint john 's .": ("saint john 's", "saint john 's"),
}


class TestExtract(unittest.TestCase):
    def test_cases(self):
        for cont, (v1, final) in CASES.items():
            w = cont.split()
            self.assertEqual(" ".join(extract_v1(w)), v1, cont)
            self.assertEqual(" ".join(extract(w)), final, cont)

    def test_type_check(self):
        self.assertTrue(type_ok("population", ["2204059"]))
        self.assertFalse(type_ok("population", ["europe"]))
        self.assertTrue(type_ok("area", ["257.54", "square", "kilometres"]))
        self.assertFalse(type_ok("population", ["12", "metres"]))
        self.assertTrue(type_ok("calling_code", ["90", "392"]))
        self.assertTrue(type_ok("elevation", ["2320", "metres"]))
        self.assertFalse(type_ok("elevation", ["2320"]))
        self.assertTrue(type_ok("capital", ["ottawa"]))
        self.assertFalse(type_ok("capital", ["1867"]))
        self.assertFalse(type_ok("capital", []))
        self.assertFalse(type_ok("capital", ["located"]))
        self.assertFalse(type_ok("subdivision", ["city"]))


if __name__ == "__main__":
    unittest.main()
