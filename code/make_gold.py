"""Build the gold question set (and a separate small threshold-tuning set) from the
Milestone 1 fact sentences plus hand-written questions that should not be answered.

    python code/make_gold.py        # -> data/gold/gold.csv, data/gold/tune.csv

This was run ONCE, and its output committed, before the chatbot was run on any of these
questions; the CSVs are the gold set, the script only documents how they were made.

Answerable questions (semi-automatic): for every question type the rules handle (the
14 Milestone 1 fact fields) we pick GOLD_TRAIN entities from the training split and
GOLD_HELDOUT from the held-out test split, take the answer from their fact sentence
("the capital of canada is ottawa ." -> ottawa) and phrase the question with one of
several hand-written natural phrasings per type, rotating so that every phrasing is
used. The phrasings were written as a user would ask, not copied from rules.py.
An entity is skipped when its fact is ambiguous (two different answers for the same
field and title), or when its question name collides with another page's.

Unanswerable questions (hand-written, ~17%): fictional places, real places whose fact is
not in the corpus (checked: the name never occurs with that fact in train/dev/test),
fields that do not apply to the entity, and questions off the topic entirely.

The tuning set uses other entities (training and dev split) and other unanswerable
questions; it may be used to choose a confidence threshold, the gold set may not.
"""

import csv
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACTS = os.path.join(ROOT, "data", "corpus", "facts.tsv")
OUT = os.path.join(ROOT, "data", "gold")
SEED = 4614
GOLD_TRAIN, GOLD_HELDOUT, TUNE_N = 8, 4, 3

FIELD_PREFIX = {
    "capital": "capital", "largest_city": "largest city", "official_language":
    "official language", "currency": "currency", "population": "population", "area": "area",
    "government": "government", "demonym": "demonym", "calling_code": "calling code",
    "continent": "continent", "country": "country", "elevation": "elevation",
}

# Hand-written phrasings, several per type ({E} entity, {X} title or subdivision type).
PHRASINGS = {
    "capital": ["What is the capital of {E}?", "Which city is the capital of {E}?",
                "What's {E}'s capital?", "Tell me the capital city of {E}.",
                "Name the capital of {E}."],
    "largest_city": ["What is the largest city in {E}?", "Which is the biggest city of {E}?",
                     "What's {E}'s largest city?", "Which city in {E} has the most people?"],
    "official_language": ["What is the official language of {E}?", "What language is spoken in {E}?",
                          "What language do people speak in {E}?",
                          "Which languages are official in {E}?"],
    "currency": ["What is the currency of {E}?", "What currency does {E} use?",
                 "What money is used in {E}?", "Which currency do they use in {E}?"],
    "population": ["What is the population of {E}?", "How many people live in {E}?",
                   "What's {E}'s population?", "How many inhabitants does {E} have?",
                   "How populous is {E}?"],
    "area": ["What is the area of {E}?", "How big is {E}?", "How many square kilometres is {E}?",
             "What's the total area of {E}?"],
    "leader": ["Who is the {X} of {E}?", "Who's {E}'s {X}?", "Who is the current {X} of {E}?",
               "Who leads {E}?"],
    "government": ["What type of government does {E} have?", "What is the government of {E}?",
                   "How is {E} governed?", "What is {E}'s form of government?"],
    "demonym": ["What is the demonym of {E}?", "What are people from {E} called?",
                "What do you call someone from {E}?", "What is the demonym for people from {E}?"],
    "calling_code": ["What is the calling code of {E}?", "What's {E}'s phone code?",
                     "What is the international dialling code for {E}?",
                     "What number do I dial to call {E}?"],
    "continent": ["What continent is {E} in?", "On which continent is {E}?",
                  "What is the continent of {E}?", "Which continent is {E} located on?"],
    "country": ["What country is {E} in?", "Where is {E}?", "Which country is {E} located in?",
                "In which country is {E}?"],
    "subdivision": ["What {X} is {E} in?", "What is the {X} of {E}?",
                    "Which {X} is {E} located in?", "In which {X} is {E}?"],
    "elevation": ["What is the elevation of {E}?", "How high is {E} above sea level?",
                  "What's {E}'s altitude?", "How far above sea level is {E}?"],
}
# Phrasings that do not name the title/type: only used when the entity has one such fact.
GENERIC = {"Who leads {E}?"}
# Leader facts are only asked about for titles a user would ask about ("who is the mayor
# of X"), not for infobox oddities like "the parliament of patna" or "the governing body".
LEADER_TITLES = {"mayor", "president", "prime minister", "governor", "monarch", "king",
                 "queen", "premier", "lord mayor", "emir", "sultan", "chief minister",
                 "governor-general", "vice president", "speaker", "chief justice"}
# Subdivision facts: the common administrative types only.
SUBDIVISION_TYPES = {"province", "state", "region", "governorate", "department", "district"}

# Questions that should NOT be answered: (question, type, kind, entity, entity split).
UNANSWERABLE_GOLD = [
    # fictional places (no such entity anywhere in the corpus)
    ("What is the capital of Gondor?", "capital", "fictional", "Gondor", "none"),
    ("What currency does Elbonia use?", "currency", "fictional", "Elbonia", "none"),
    ("What is the population of Freedonia?", "population", "fictional", "Freedonia", "none"),
    ("What is the capital of Qwertyland?", "capital", "fictional", "Qwertyland", "none"),
    ("What language is spoken in Genovia?", "official_language", "fictional", "Genovia", "none"),
    ("Who is the king of Latveria?", "leader", "fictional", "Latveria", "none"),
    ("What continent is Ruritania in?", "continent", "fictional", "Ruritania", "none"),
    ("What are people from Sokovia called?", "demonym", "fictional", "Sokovia", "none"),
    # real places that are not pages of the corpus; the asked fact never occurs in it
    ("What is the population of Moose Jaw?", "population", "not_in_corpus", "Moose Jaw", "none"),
    ("How high is Zermatt above sea level?", "elevation", "not_in_corpus", "Zermatt", "none"),
    ("Who is the mayor of Canmore?", "leader", "not_in_corpus", "Canmore", "none"),
    ("What is the area of Dubbo?", "area", "not_in_corpus", "Dubbo", "none"),
    ("What is the population of Kiruna?", "population", "not_in_corpus", "Kiruna", "none"),
    ("What is the elevation of Ushuaia?", "elevation", "not_in_corpus", "Ushuaia", "none"),
    ("Who is the mayor of Lethbridge?", "leader", "not_in_corpus", "Lethbridge", "none"),
    ("How many people live in Rotorua?", "population", "not_in_corpus", "Rotorua", "none"),
    ("What is the area of Chefchaouen?", "area", "not_in_corpus", "Chefchaouen", "none"),
    ("What is the population of Nanaimo?", "population", "not_in_corpus", "Nanaimo", "none"),
    # the field does not apply to the entity (entity is in the corpus)
    ("What is the capital of Calgary?", "capital", "not_applicable", "Calgary", "PAGE"),
    ("Who is the mayor of Australia?", "leader", "not_applicable", "Australia", "PAGE"),
    ("What is the largest city of Lagos?", "largest_city", "not_applicable", "Lagos", "PAGE"),
    ("What is the official language of Asia?", "official_language", "not_applicable", "Asia", "none"),
    ("What country is Brazil in?", "country", "not_applicable", "Brazil", "PAGE"),
    ("What is the elevation of Africa?", "elevation", "not_applicable", "Africa", "none"),
    ("What state is Canada in?", "subdivision", "not_applicable", "Canada", "PAGE"),
    ("Who is the king of the United States?", "leader", "not_applicable", "United States", "PAGE"),
    # off the topic entirely
    ("Who wrote Hamlet?", "none", "off_topic", "", "none"),
    ("What is the boiling point of water?", "none", "off_topic", "", "none"),
    ("How do I bake bread?", "none", "off_topic", "", "none"),
    ("What is the capital of happiness?", "capital", "off_topic", "happiness", "none"),
    ("Who won the 2010 World Cup?", "none", "off_topic", "", "none"),
    ("What is the square root of 144?", "none", "off_topic", "", "none"),
    ("What's your favourite colour?", "none", "off_topic", "", "none"),
    ("Who is the president of the chess club?", "leader", "off_topic", "the chess club", "none"),
]

UNANSWERABLE_TUNE = [
    ("What is the capital of Mordor?", "capital", "fictional", "Mordor", "none"),
    ("What is the population of Gotham?", "population", "fictional", "Gotham", "none"),
    ("Who is the mayor of Gimli?", "leader", "not_in_corpus", "Gimli", "none"),
    ("What is the area of Tromsø?", "area", "not_in_corpus", "Tromsø", "none"),
    ("What is the currency of Edmonton?", "currency", "not_applicable", "Edmonton", "PAGE"),
    ("Who is the mayor of Europe?", "leader", "not_applicable", "Europe", "none"),
    ("Who painted the Mona Lisa?", "none", "off_topic", "", "none"),
    ("What is 2 plus 2?", "none", "off_topic", "", "none"),
]


def display_name(page):
    """How a user would type the entity: 'Charlotte, North Carolina' -> Charlotte,
    'Georgia (country)' -> Georgia."""
    name = re.sub(r"\s*\(.*\)$", "", page)
    return re.sub(r",.*$", "", name).strip()


def load_facts():
    """(page, field, x) -> set of answers, with split and fact sentence."""
    facts = defaultdict(set)
    meta = {}
    with open(FACTS, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            s, field = row["sentence"], row["field"]
            if not s.endswith(" ."):
                continue
            if field in ("leader", "subdivision"):
                m = re.match(r"^the (?P<x>.+?) of (?P<e>.+?) is (?P<a>.+) \.$", s)
            elif field in FIELD_PREFIX:
                m = re.match(rf"^the {FIELD_PREFIX[field]} of (?P<e>.+?) is (?P<a>.+) \.$", s)
            else:
                m = None
            if not m:
                continue
            ans = m.group("a").split()
            if ans[0] in ("the", "a", "an") and len(ans) > 1:
                ans = ans[1:]
            key = (row["page"], field, m.groupdict().get("x"))
            facts[key].add(" ".join(ans))
            meta[key] = (row["split"], s)
    return facts, meta


def build():
    facts, meta = load_facts()
    names = Counter(display_name(p) for p in {k[0] for k in facts})
    page_split = {k[0]: meta[k][0] for k in facts}
    n_titles = Counter((k[0], k[1]) for k in facts)        # leader facts per page
    rng = random.Random(SEED)

    pools = defaultdict(list)          # (field, split) -> candidate keys
    for key, answers in facts.items():
        page, field, x = key
        if len(answers) != 1 or names[display_name(page)] != 1:
            continue                   # ambiguous fact or ambiguous name: skip
        if (field == "leader" and x not in LEADER_TITLES) or \
                (field == "subdivision" and x not in SUBDIVISION_TYPES):
            continue
        pools[(field, meta[key][0])].append(key)
    for v in pools.values():
        v.sort()
        rng.shuffle(v)

    # A page may be asked about for several fields within one set (there are only ~22
    # held-out test pages), but the tuning set never uses a page of the gold set.
    gold_pages = set()
    gold, tune = [], []

    def take(field, split, n, out, phr_offset, exclude=frozenset()):
        got = 0
        for key in pools[(field, split)]:
            if got == n:
                break
            if key[0] in exclude:
                continue
            out.append((key, phr_offset + got))
            got += 1
        if got < n:
            raise RuntimeError(f"only {got} {split} entities for {field}")

    for field in PHRASINGS:
        take(field, "train", GOLD_TRAIN, gold, 0)
        take(field, "test", GOLD_HELDOUT, gold, GOLD_TRAIN)
    gold_pages.update(key[0] for key, _ in gold)
    for field in PHRASINGS:            # tuning set: other pages, train + dev split
        take(field, "train", 2, tune, 1, gold_pages)
        take(field, "dev", TUNE_N - 2, tune, 0, gold_pages)

    def rows(selected, unans, prefix):
        out = []
        for (key, i) in selected:
            page, field, x = key
            phrasings = PHRASINGS[field]
            j = i % len(phrasings)
            if phrasings[j] in GENERIC and n_titles[(page, field)] > 1:
                j = (j + 1) % len(phrasings)
            name = display_name(page)
            q = phrasings[j].format(E=name, X=x or "")
            if name.endswith("s"):     # "the Bahamas's capital" -> "the Bahamas' capital"
                q = q.replace(f"{name}'s ", f"{name}' ")
            split, sentence = meta[key]
            out.append({"question": q, "gold_answer": next(iter(facts[key])),
                        "question_type": field, "answer_in_corpus": "yes",
                        "entity": display_name(page),
                        "entity_split": "train" if split == "train" else "heldout",
                        "unanswerable_kind": "", "phrasing": phrasings[j],
                        "source_fact": sentence})
        for q, field, kind, ent, split in unans:
            if split == "PAGE":
                page = next(p for p in page_split if display_name(p) == ent)
                split = "train" if page_split[page] == "train" else "heldout"
            out.append({"question": q, "gold_answer": "", "question_type": field,
                        "answer_in_corpus": "no", "entity": ent, "entity_split": split,
                        "unanswerable_kind": kind, "phrasing": "hand-written",
                        "source_fact": ""})
        rng.shuffle(out)
        for n, r in enumerate(out, 1):
            r["id"] = f"{prefix}{n:03d}"
        return out

    return rows(gold, UNANSWERABLE_GOLD, "q"), rows(tune, UNANSWERABLE_TUNE, "t")


COLUMNS = ["id", "question", "gold_answer", "question_type", "answer_in_corpus", "entity",
           "entity_split", "unanswerable_kind", "phrasing", "source_fact"]


def main():
    gold, tune = build()
    os.makedirs(OUT, exist_ok=True)
    for name, rows in (("gold.csv", gold), ("tune.csv", tune)):
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        c = Counter(r["question_type"] for r in rows)
        print(f"{name}: {len(rows)} questions, {sum(r['answer_in_corpus'] == 'no' for r in rows)} "
              f"should not be answered; entity split "
              f"{dict(Counter(r['entity_split'] for r in rows))}")
        print("  per type: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
