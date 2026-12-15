"""Normalising user text like the Milestone 1 corpus, and extracting an answer from a
continuation.

Milestone 1 (code/tokenization.py and code/infobox.py in that repository) built every
fact sentence by lowercasing, NFC-normalising, turning dashes into '-', removing
thousands separators and bracketed asides, splitting punctuation off with NLTK's
word_tokenize, and keeping word tokens with internal - ' . / & (porto-novo, st., at&t).
Entity names drop a ", State" suffix and a "(...)" disambiguator ("Charlotte, North
Carolina" -> charlotte, "Georgia (country)" -> georgia), and a fixed list of country
names takes "the" ("the united states", "the netherlands", "the comoros"). The functions
below redo exactly those steps with the standard library, so a captured entity becomes
the same tokens the model was trained on.
"""

import re
import unicodedata

# ---------------------------------------------------------------------- normalisation
DASHES_RE = re.compile(r"[‐‑‒–—―−]")
QUOTES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "`": "'", "“": '"', "”": '"', "„": '"'})
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
PAREN_RE = re.compile(r"\s*(?:\([^()]*\)|\[[^\[\]]*\])")
# Same token shape as Milestone 1's WORD_RE (word with internal - ' . / &, optional final .)
TOKEN_RE = re.compile(r"'s\b|[^\W_](?:[\w'\-./&]*[^\W_])?\.?|[.,;:!?%]")

# Milestone 1's THE_NAME_RE (infobox.py), lowercased: country names written with "the".
THE_NAME_RE = re.compile(
    r"^(united |republic |democratic |central african|dominican republic|czech republic|"
    r"kingdom |state of |federated |holy see|philippines|netherlands|bahamas|gambia|"
    r"maldives|comoros|marshall islands|solomon islands|vatican city)")


def clean_question(text):
    """Lowercase, unify quotes/dashes, squeeze spaces, drop final ?!. (rules match this)."""
    text = unicodedata.normalize("NFC", text).translate(QUOTES).lower()
    text = DASHES_RE.sub("-", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s*[?!.]+$", "", text).strip()


def tokenize(text):
    """Tokenise like the corpus: lowercase, punctuation split off, quotes dropped."""
    text = unicodedata.normalize("NFC", text).translate(QUOTES).lower()
    text = DASHES_RE.sub("-", text)
    text = THOUSANDS_RE.sub("", text)
    text = PAREN_RE.sub("", text)
    text = re.sub(r"'s\b", " 's", text)            # word_tokenize: "canada's" -> canada 's
    return TOKEN_RE.findall(text.replace('"', " "))


def normalize_entity(raw, keep_suffix=False):
    """A captured entity -> its corpus tokens, e.g. "Charlotte, North Carolina" ->
    ['charlotte'] (with keep_suffix: ['charlotte', ',', 'north', 'carolina']),
    "United States" -> ['the', 'united', 'states'], "St. John's" -> ['st.', 'john', "'s"]."""
    raw = raw.strip().strip("\"")
    raw = re.sub(r"\s*\(.*\)$", "", raw)           # "georgia (country)" -> georgia
    if not keep_suffix:
        raw = re.sub(r",.*$", "", raw)             # "charlotte, north carolina" -> charlotte
    toks = [t for t in tokenize(raw) if t not in {".", ";", ":", "!", "?", "%"}]
    if not keep_suffix or toks[-1:] == [","]:
        toks = [t for t in toks if t != ","]
    lead = " ".join(toks[:3])                      # "the city of X" / "country of X" -> X
    m = re.match(r"(?:the )?(?:city|country|town|nation) of ", lead + " ")
    if m and len(m.group(0).split()) < len(toks):
        toks = toks[len(m.group(0).split()):]
    if toks and toks[0] != "the" and THE_NAME_RE.match(" ".join(toks) + " "):
        toks = ["the"] + toks
    return toks


def entity_variants(raw):
    """Every corpus form an entity may have, most likely first. Milestone 1 mostly drops
    a ", State" suffix but kept it for some US cities ("anaheim , california is a city in
    ..."), and "the" is not always predictable ("the cook islands"). The chatbot tries the
    prefixes of all variants and keeps the most probable ones."""
    forms = [normalize_entity(raw)]
    if "," in raw:
        forms.append(normalize_entity(raw, keep_suffix=True))
    for f in list(forms):
        if f[:1] == ["the"] and len(f) > 1:
            forms.append(f[1:])
        elif f:
            forms.append(["the"] + f)
    out = []
    for f in forms:
        if f and f not in out:
            out.append(f)
    return out


# ---------------------------------------------------------------------- extraction
PUNCT = {".", ",", ";", ":", "!", "?", "%"}
SENTENCE_END = {".", "!", "?", ";", ":"}
CONJUNCTIONS = {"and", "or", "but", "nor", "while", "although", "though", "because",
                "which", "who", "that", "whose", "where", "when"}
PREPOSITIONS = {"of", "in", "on", "at", "by", "for", "from", "to", "with", "within",
                "into", "near", "since", "until", "after", "before", "during", "under",
                "over", "between", "among", "about", "as", "per", "via", "than", "like"}
ARTICLES = {"the", "a", "an"}
# A continuation that reaches "." this quickly with no comma is "fact-shaped": the model
# reproduced a whole fact sentence, so everything up to "." is the answer.
FACT_SHAPE_MAX = 8


def extract_v1(words):
    """First version (the assignment's): leading article dropped, then tokens up to the
    first punctuation mark, conjunction or preposition."""
    i = 1 if words and words[0] in ARTICLES else 0
    out = []
    for w in words[i:]:
        if w in PUNCT or w in CONJUNCTIONS or w in PREPOSITIONS:
            break
        out.append(w)
    return out


# Even in a fact-shaped continuation these words start a clause, not a name:
# "a city in the united states ." -> "city".
FACT_STOP = {"in", "is", "was", "are", "were", "located", "which", "who", "that", "has",
             "have", "had", "on", "at", "near", "from"}


def extract(words):
    """Final extractor. If the continuation is "fact-shaped" (it ends in "." within
    FACT_SHAPE_MAX tokens and contains no comma), the answer is everything before the
    "." up to the first FACT_STOP word, which keeps "english and french", "bosnia and
    herzegovina", "kingdom of the netherlands" and "90 392" whole. Otherwise (a
    prose-like continuation) fall back to extract_v1. A leading article is dropped."""
    if "." in words:
        end = words.index(".")
        head = words[:end]
        if 0 < end <= FACT_SHAPE_MAX and "," not in head:
            if head[0] in ARTICLES and len(head) > 1:
                head = head[1:]
            out = []
            for w in head:
                if w in FACT_STOP:
                    break
                out.append(w)
            return out
    return extract_v1(words)


NUMERIC_FIELDS = {"population", "area", "elevation", "calling_code"}
NUMBER_RE = re.compile(r"^\d[\d.]*$")


# Words that start a description, not a name ("the capital of belarus is located ...",
# "the province of kobe is city ..."): seen as answers in runs/tune_threshold.txt.
NOT_A_NAME = {"located", "based", "situated", "divided", "planned", "known", "home", "one",
              "also", "city", "town", "country", "capital", "part", "seat", "largest", "main",
              "famous", "considered", "made", "used", "called", "named", "the", "a", "an"}


def type_ok(field, answer):
    """A cheap sanity check of the answer's type: numeric fields must start with a
    number; every other field must not be a bare number nor start with a word that
    begins a description rather than a name."""
    if not answer:
        return False
    if field in NUMERIC_FIELDS:      # shapes of the Milestone 1 templates
        if not all(NUMBER_RE.match(w) for w in answer[:1]):
            return False
        rest = answer[1:]
        if field == "area":
            return rest == ["square", "kilometres"]
        if field == "elevation":
            return rest == ["metres"]
        return all(NUMBER_RE.match(w) for w in rest)   # population, calling code ("90 392")
    if answer[0] in NOT_A_NAME:
        return False
    return not all(NUMBER_RE.match(w) for w in answer)


# ---------------------------------------------------------------------- display
SMALL_WORDS = {"of", "and", "the", "de", "da", "do", "du", "la", "le", "del", "von", "van",
               "y", "e", "al", "el", "bin", "on", "in", "a", "an", "or", "under"}


def titlecase(tokens):
    out = []
    for i, t in enumerate(tokens):
        if t.isdigit() or (i > 0 and t in SMALL_WORDS):
            out.append(t)
        else:
            out.append("-".join(p[:1].upper() + p[1:] for p in t.split("-")))
    return " ".join(out)


def detokenize(tokens):
    s = " ".join(tokens)
    return re.sub(r" ([.,;:!?%])", r"\1", s).replace(" 's", "'s")


def format_number(tok):
    if re.fullmatch(r"\d{4,}", tok):
        return f"{int(tok):,}"
    return tok
