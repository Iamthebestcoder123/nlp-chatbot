"""The rule layer: coverage, ordering, entity normalisation, and that every prefix it
builds is exactly the start of a real Milestone 1 fact sentence (no model needed)."""

import csv
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

import rules
from text import clean_question, entity_variants, normalize_entity

FACT_FIELDS = set(rules.TEMPLATES)

# Pages whose fact sentences use a different name than the page title (Milestone 1 took
# the infobox's common_name): no normalisation rule can recover these, see design note.
ALIASES = {"City of Ekurhuleni Metropolitan Municipality", "City of Tshwane Metropolitan Municipality",
           "Ciudad Nezahualcóyotl", "Czech Republic", "Córdoba, Argentina", "Danish Realm",
           "EThekwini Metropolitan Municipality", "Ecuador", "Jilin City", "Kaohsiung",
           "Luxembourg City", "Medina", "Nelson Mandela Bay Metropolitan Municipality",
           "New York City", "Pimpri-Chinchwad", "Republic of Ireland", "Republic of the Congo",
           "Sahrawi Arab Democratic Republic", "Saint Peter Port", "Saint-Pierre, Saint Pierre and Miquelon",
           "Taichung", "Tainan", "Taoyuan, Taiwan", "United Arab Emirates", "City of Brussels",
           "City of San Marino"}
# Pages whose name Milestone 1 dropped altogether ("the population of is 27600 ."): the
# 'okina in Nukuʻalofa and the dotted capital İ are not Latin letters to its tokenizer.
BROKEN = {"Nukuʻalofa", "İzmir"}

# question -> (field, normalised entity, x)
CASES = {
    "What is the capital of Canada?": ("capital", "canada", None),
    "Which city is the capital of the United States?": ("capital", "the united states", None),
    "What's Kenya's capital?": ("capital", "kenya", None),
    "what is the capital of united states": ("capital", "the united states", None),
    "What is the largest city in Canada?": ("largest_city", "canada", None),
    "What's Ghana's biggest city?": ("largest_city", "ghana", None),
    "What language is spoken in Djibouti?": ("official_language", "djibouti", None),
    "What is the official language of Malta?": ("official_language", "malta", None),
    "What currency does Japan use?": ("currency", "japan", None),
    "What is the currency of Colombia?": ("currency", "colombia", None),
    "How many people live in Calgary?": ("population", "calgary", None),
    "What's the population of São Paulo?": ("population", "são paulo", None),
    "How big is Bangladesh?": ("area", "bangladesh", None),
    "What is the area of La Plata?": ("area", "la plata", None),
    "How high is Thimphu above sea level?": ("elevation", "thimphu", None),
    "What's the elevation of Pointe-Noire?": ("elevation", "pointe-noire", None),
    "Who is the mayor of Harare?": ("leader", "harare", "mayor"),
    "Who is Zambia's president?": ("leader", "zambia", "president"),
    "Who runs Zambia?": ("leader", "zambia", None),
    "What kind of government does Kenya have?": ("government", "kenya", None),
    "What is the government of North Macedonia?": ("government", "north macedonia", None),
    "What are people from Sweden called?": ("demonym", "sweden", None),
    "What is the demonym for Bern?": ("demonym", "bern", None),
    "What is the calling code for Fiji?": ("calling_code", "fiji", None),
    "What's Germany's phone code?": ("calling_code", "germany", None),
    "What continent is Baku in?": ("continent", "baku", None),
    "What is the continent of Kazan?": ("continent", "kazan", None),
    "Which province is Barquisimeto in?": ("subdivision", "barquisimeto", "province"),
    "What state is Charlotte, North Carolina in?": ("subdivision", "charlotte", "state"),
    "Which country is Barcelona in?": ("country", "barcelona", None),
    "Where is Faisalabad?": ("country", "faisalabad", None),
    "Tell me the population of Tokyo": ("population", "tokyo", None),
    "What is the area of Georgia (country)?": ("area", "georgia", None),
    "Who is the prime minister of the Bahamas?": ("leader", "the bahamas", "prime minister"),
    "What is the capital of the Comoros?": ("capital", "the comoros", None),
    "what is the capital of comoros": ("capital", "the comoros", None),
}


class TestRules(unittest.TestCase):
    def test_at_least_fifteen_rules_with_comments(self):
        self.assertGreaterEqual(len(rules.RULES), 15)
        for r in rules.RULES:
            self.assertTrue(r.comment, r.name)

    def test_two_phrasings_per_field(self):
        per_field = {}
        for r in rules.RULES:
            per_field[r.field] = per_field.get(r.field, 0) + 1
        for f in FACT_FIELDS:
            self.assertGreaterEqual(per_field.get(f, 0), 2, f)

    def test_cases(self):
        for q, (field, entity, x) in CASES.items():
            hit = rules.match(clean_question(q))
            self.assertIsNotNone(hit, q)
            _, f, e, gx = hit
            self.assertEqual(f, field, q)
            self.assertEqual(" ".join(normalize_entity(e)), entity, q)
            self.assertEqual(gx, x, q)

    def test_specific_before_general(self):
        """'largest city' must not be read as 'capital'; 'what state' not as 'country'."""
        self.assertEqual(rules.match("what is the largest city of canada")[1], "largest_city")
        self.assertEqual(rules.match("what state is austin in")[1], "subdivision")
        self.assertEqual(rules.match("what country is austin in")[1], "country")

    def test_followups(self):
        self.assertEqual(rules.match("and its population")[1], "population")
        self.assertEqual(rules.match("what about its currency")[1], "currency")
        self.assertEqual(rules.match("what about france")[1], rules.FOLLOWUP_ENTITY)
        self.assertEqual(rules.match("and the mayor")[1:4:2], ("leader", "mayor"))

    def test_no_match(self):
        for q in ["tell me about cats", "what is the meaning of life", "i like trains"]:
            self.assertIsNone(rules.match(clean_question(q)), q)

    def test_prefixes_are_corpus_prefixes(self):
        """For every training fact (except the reversed "X is the capital of Y" and
        leader titles that already name a place, "the governor of lagos state is"),
        asking about the page by its title (as a user would write it) yields a prefix
        the fact sentence starts with: the entity is normalised exactly like the corpus."""
        checked, failed = 0, []
        with open(os.path.join(ROOT, "data", "corpus", "facts.tsv"), encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                field, page, sentence = row["field"], row["page"], row["sentence"]
                if row["split"] != "train" or page in ALIASES | BROKEN:
                    continue
                if field == "capital" and not sentence.startswith("the capital of"):
                    continue
                x = None
                if field in ("leader", "subdivision"):
                    x = sentence.split(" of ")[0][len("the "):]
                pres = [p for form in entity_variants(page)
                        for p in rules.prefixes(field, " ".join(form), x)]
                if any(sentence.startswith(p + " ") for p in pres):
                    checked += 1
                elif field != "leader":
                    failed.append(f"{page!r}: {pres[0]!r} vs {sentence!r}")
        self.assertEqual(failed, [], "\n" + "\n".join(failed))
        self.assertGreater(checked, 6000)


if __name__ == "__main__":
    unittest.main()

