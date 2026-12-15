"""The rule layer: an ordered list of (regular expression, prefix templates) rules.

Rules are tried in order on the cleaned question (text.clean_question: lowercase, no final
"?"), and the first match wins, so they go from specific to general. A rule captures the
entity as group `e` and, for leaders and subdivisions, the title/type as group `x`.
Its templates are exactly the Milestone 1 fact-sentence templates (code/infobox.py
there) cut just before the answer, e.g. "The capital of {Canada} is {Ottawa}." ->
"the capital of {e} is". When a rule has several templates (or `x` was not given, so
every common title/type is tried), the chatbot generates for each one and keeps the most
confident answer.

Pronouns ("it", "its", "there", "that city", ...) captured as the entity are resolved to
the last entity of the conversation by the chatbot, which is how follow-ups work.
"""

import re
from collections import namedtuple

Rule = namedtuple("Rule", "name pattern field templates comment")

# Titles and subdivision types that occur in the Milestone 1 fact sentences (most
# frequent first). When the user does not name one ("who runs X?") all are tried.
LEADER_TITLES = ["mayor", "president", "prime minister", "governor", "monarch", "king",
                 "chief justice", "vice president", "speaker", "governor-general",
                 "chairman", "party secretary"]
SUBDIVISION_TYPES = ["province", "state", "region", "governorate", "department",
                     "district", "island", "federal subject", "territory", "division",
                     "county", "oblast", "municipality", "parish", "emirate"]

TITLE = (r"(?P<x>lord mayor|mayor|vice[ -]president|president|deputy prime minister|"
         r"prime minister|governor[ -]general|governor|monarch|king|queen|chief justice|"
         r"speaker|chairman|party secretary)")
SUBDIV = (r"(?P<x>federal subject|province|state|region|governorate|department|district|"
          r"island|territory|division|county|oblast|municipality|parish|emirate)")

TEMPLATES = {
    "capital": ["the capital of {e} is"],
    "largest_city": ["the largest city of {e} is"],
    "official_language": ["the official language of {e} is"],
    "currency": ["the currency of {e} is"],
    "population": ["the population of {e} is"],
    "area": ["the area of {e} is"],
    "leader": ["the {x} of {e} is"],
    "government": ["the government of {e} is"],
    "demonym": ["the demonym of {e} is"],
    "calling_code": ["the calling code of {e} is"],
    "continent": ["the continent of {e} is"],
    "country": ["the country of {e} is", "{e} is a city in"],
    "subdivision": ["the {x} of {e} is"],
    "elevation": ["the elevation of {e} is"],
}

# Words that name a field, for the generic and follow-up rules ("and its currency?").
FIELD_WORDS = [
    ("largest_city", r"(?:largest|biggest) city"),
    ("capital", r"capital(?: city)?"),
    ("official_language", r"(?:official )?languages?"),
    ("currency", r"currency|money"),
    ("population", r"population|number of (?:people|inhabitants)"),
    ("area", r"area|size|surface area"),
    ("government", r"(?:form of |type of |system of )?government|political system"),
    ("demonym", r"demonym"),
    ("calling_code", r"(?:international )?(?:calling|dialling|dialing|phone|telephone) code"),
    ("continent", r"continent"),
    ("elevation", r"elevation|altitude|height"),
    ("leader", TITLE),
    ("subdivision", SUBDIV),
    ("country", r"country"),
]
FIELD_RE = "|".join(f"(?P<f_{name}>{pat.replace('(?P<x>', '(?:')})" for name, pat in FIELD_WORDS)

GREETING, GOODBYE, THANKS, HELP, FOLLOWUP_FIELD, FOLLOWUP_ENTITY = (
    "greeting", "goodbye", "thanks", "help", "followup_field", "followup_entity")

E = r"(?P<e>.+?)"          # the entity: lazy, so trailing words like "located" stay out
POSS = r"(?P<e>.+?)(?:'s|')"   # "canada's", "the bahamas'"


def _r(name, pattern, field, templates=None, comment=""):
    return Rule(name, re.compile(pattern), field,
                TEMPLATES.get(field, []) if templates is None else templates, comment)


RULES = [
    # ---- conversation management (no model call)
    # greetings: reply with a greeting and what the bot can do
    _r("greeting", r"^(?:hi|hello|hey|good (?:morning|afternoon|evening)|greetings)\b.*$", GREETING, [],
       "greetings: reply with a greeting and what the bot can do"),
    # ends the conversation
    _r("goodbye", r"^(?:bye|goodbye|quit|exit|see you|that's all)\b.*$", GOODBYE, [],
       "ends the conversation"),
    # thanks: polite reply, no model call
    _r("thanks", r"^(?:thanks|thank you|cheers)\b.*$", THANKS, [],
       "thanks: polite reply, no model call"),
    # help: lists the kinds of questions the bot can answer
    _r("help", r"^(?:help|what can you do|what do you know(?: about)?|what can i ask(?: you)?)$", HELP, [],
       "help: lists the kinds of questions the bot can answer"),

    # ---- follow-ups: a field word without an entity, or an entity without a field
    # "and its population?": new field, entity from memory
    _r("followup_field", rf"^(?:and |what about |how about |and what about )?(?:its |their |the )?(?:{FIELD_RE})$",
       FOLLOWUP_FIELD, [], "\"and its population?\": new field, entity from memory"),
    # "what about france?": new entity, field from memory
    _r("followup_entity", rf"^(?:and |what about |how about |and what about ){E}$", FOLLOWUP_ENTITY, [],
       "\"what about france?\": new entity, field from memory"),

    # ---- largest city (before capital: "what is the largest city ..." must not hit capital)
    # "what is the largest city of X" / "which is the biggest city in X"
    _r("largest_city_of", rf"^(?:what|which)(?:'s| is)? (?:the )?(?:largest|biggest|most populous) city (?:of|in) {E}$",
       "largest_city", None, "\"what is the largest city of X\" / \"which is the biggest city in X\""),
    # "what's X's largest city"
    _r("largest_city_poss", rf"^(?:what|which)(?:'s| is) {POSS} (?:largest|biggest) city$",
       "largest_city", None, "\"what's X's largest city\""),

    # ---- capital
    # "what is the capital of X" / "which city is the capital of X"
    _r("capital_of", rf"^(?:what|which)(?: city)?(?:'s| is) (?:the )?capital(?: city)? of {E}$",
       "capital", None, "\"what is the capital of X\" / \"which city is the capital of X\""),
    # "what's X's capital"
    _r("capital_poss", rf"^(?:what|which)(?: city)?(?:'s| is) {POSS} capital(?: city)?$",
       "capital", None, "\"what's X's capital\""),
    # "where is the capital of X" / "name the capital of X"
    _r("capital_where", rf"^(?:where is|name) the capital(?: city)? of {E}$",
       "capital", None, "\"where is the capital of X\" / \"name the capital of X\""),

    # ---- official language
    # "what language is spoken in X"
    _r("language_spoken", rf"^(?:what|which) languages? (?:is|are) (?:spoken|used|official) in {E}$",
       "official_language", None, "\"what language is spoken in X\""),
    # "what language do they speak in X"
    _r("language_speak", rf"^(?:what|which) languages? do (?:they|people|you) speak in {E}$",
       "official_language", None, "\"what language do they speak in X\""),
    # "what is the official language of X"
    _r("language_of", rf"^(?:what|which)(?:'s| is| are) (?:the )?(?:official )?languages? (?:of|in) {E}$",
       "official_language", None, "\"what is the official language of X\""),

    # ---- currency
    # "what is the currency of X"
    _r("currency_of", rf"^(?:what|which)(?:'s| is) (?:the )?(?:currency|money) (?:of|in|used in) {E}$",
       "currency", None, "\"what is the currency of X\""),
    # "what currency is used in X" / "what money do they use in X"
    _r("currency_used_in", rf"^(?:what|which) (?:currency|money) (?:is used|do they use|do people use|is spent) in {E}$",
       "currency", None, "\"what currency is used in X\" / \"what money do they use in X\""),
    # "what currency does X use"
    _r("currency_does_use", rf"^(?:what|which) (?:currency|money) (?:does|do) {E} use$",
       "currency", None, "\"what currency does X use\""),

    # ---- population
    # "how many people live in X"
    _r("population_howmany", rf"^how many (?:people|inhabitants|residents|citizens) (?:live|are there|reside|are) in {E}$",
       "population", None, "\"how many people live in X\""),
    # "how many people does X have"
    _r("population_howmany2", rf"^how many (?:people|inhabitants|residents) (?:does|do) {E} have$",
       "population", None, "\"how many people does X have\""),
    # "what is the population of X"
    _r("population_of", rf"^(?:what|how big)(?:'s| is) (?:the )?population of {E}$",
       "population", None, "\"what is the population of X\""),
    # "what's X's population"
    _r("population_poss", rf"^(?:what|how big)(?:'s| is) {POSS} population$",
       "population", None, "\"what's X's population\""),
    # "how populous is X"
    _r("population_populous", rf"^how (?:populous|populated|crowded) is {E}$",
       "population", None, "\"how populous is X\""),

    # ---- area
    # "how big is X" (size, read as area)
    _r("area_howbig", rf"^how (?:big|large) is {E}(?: in (?:area|square kilometres|square kilometers|km2))?$",
       "area", None, "\"how big is X\" (size, read as area)"),
    # "what is the area of X"
    _r("area_of", rf"^(?:what|how big)(?:'s| is) (?:the )?(?:area|size|surface area) of {E}$",
       "area", None, "\"what is the area of X\""),
    # "what's X's area"
    _r("area_poss", rf"^(?:what|how big)(?:'s| is) {POSS} (?:area|size)$",
       "area", None, "\"what's X's area\""),
    # "how many square kilometres is X"
    _r("area_km", rf"^how many square (?:kilometres|kilometers|km) is {E}$",
       "area", None, "\"how many square kilometres is X\""),

    # ---- elevation
    # "how high is X (above sea level)"
    _r("elevation_howhigh", rf"^how (?:high|high up|elevated|far above sea level) is {E}(?: above sea level)?$",
       "elevation", None, "\"how high is X (above sea level)\""),
    # "what is the elevation of X"
    _r("elevation_of", rf"^(?:what|how high)(?:'s| is) (?:the )?(?:elevation|altitude|height) of {E}$",
       "elevation", None, "\"what is the elevation of X\""),
    # "what's X's altitude"
    _r("elevation_poss", rf"^(?:what|how high)(?:'s| is) {POSS} (?:elevation|altitude)$",
       "elevation", None, "\"what's X's altitude\""),

    # ---- leaders: named title, then possessive, then generic "who runs X" (all titles)
    # "who is the mayor|president|prime minister|... of X"
    _r("leader_title", rf"^who(?:'s| is| was) (?:the )?(?:current )?{TITLE} of {E}$",
       "leader", None, "\"who is the mayor|president|prime minister|... of X\""),
    # "who is X's mayor|president|..."
    _r("leader_poss", rf"^who(?:'s| is) {POSS} (?:current )?{TITLE}$",
       "leader", None, "\"who is X's mayor|president|...\""),
    # "who leads|runs|governs X" (tries every common title)
    _r("leader_generic", rf"^who (?:leads|runs|governs|rules|is in charge of|is the leader of|heads) {E}$",
       "leader", None, "\"who leads|runs|governs X\" (tries every common title)"),

    # ---- government
    # "what kind of government does X have"
    _r("government_type", rf"^what (?:type|kind|form|sort) of government (?:does|do) {E} have$",
       "government", None, "\"what kind of government does X have\""),
    # "what is the government of X"
    _r("government_of", rf"^(?:what|which)(?:'s| is) (?:the )?(?:government|form of government|political system) of {E}$",
       "government", None, "\"what is the government of X\""),
    # "how is X governed"
    _r("government_how", rf"^how is {E} (?:governed|ruled|run)$",
       "government", None, "\"how is X governed\""),

    # ---- demonym
    # "what are people from X called" / "what do you call someone from X"
    _r("demonym_called", rf"^what (?:are|do you call) (?:the )?(?:people|someone|a person|residents|inhabitants|citizens) (?:from|of|in) {E}(?: called)?$",
       "demonym", None, "\"what are people from X called\" / \"what do you call someone from X\""),
    # "what is the demonym of X"
    _r("demonym_of", rf"^(?:what|which)(?:'s| is) (?:the )?demonym (?:of|for) {E}$",
       "demonym", None, "\"what is the demonym of X\""),

    # ---- calling code
    # "what is the calling code of X"
    _r("calling_code_of", rf"^(?:what|which)(?:'s| is) (?:the )?(?:international )?(?:calling|dialling|dialing|phone|telephone|country) code (?:of|for) {E}$",
       "calling_code", None, "\"what is the calling code of X\""),
    # "what's X's phone code"
    _r("calling_code_poss", rf"^(?:what|which)(?:'s| is) {POSS} (?:international )?(?:calling|dialling|dialing|phone|telephone|country) code$",
       "calling_code", None, "\"what's X's phone code\""),
    # "what number do I dial to call X"
    _r("calling_code_dial", rf"^what (?:number|code) do (?:i|you) dial (?:to call|for) {E}$",
       "calling_code", None, "\"what number do I dial to call X\""),

    # ---- continent
    # "what continent is X in"
    _r("continent_in", rf"^(?:what|which) continent (?:is|are) {E} (?:in|on|part of|located in|located on)$",
       "continent", None, "\"what continent is X in\""),
    # "what is the continent of X"
    _r("continent_of", rf"^(?:what|which)(?:'s| is) (?:the )?continent of {E}$",
       "continent", None, "\"what is the continent of X\""),
    # "on which continent is X"
    _r("continent_on", rf"^on (?:what|which) continent is {E}(?: located)?$",
       "continent", None, "\"on which continent is X\""),

    # ---- subdivision (before country: "what state is X in" vs "what country is X in")
    # "what state|province|region is X in"
    _r("subdivision_in", rf"^(?:what|which) {SUBDIV} is {E} (?:in|located in|part of)$",
       "subdivision", None, "\"what state|province|region is X in\""),
    # "what is the state|province|... of X"
    _r("subdivision_of", rf"^(?:what|which)(?:'s| is) (?:the )?{SUBDIV} of {E}$",
       "subdivision", None, "\"what is the state|province|... of X\""),
    # "which state or province is X in" (tries every type)
    _r("subdivision_generic", rf"^(?:what|which) (?:state or province|province or state|part of the country|administrative region) is {E} in$",
       "subdivision", None, "\"which state or province is X in\" (tries every type)"),

    # ---- country of a city
    # "what country is X in"
    _r("country_in", rf"^(?:what|which) country is {E} (?:in|located in|part of|found in)$",
       "country", None, "\"what country is X in\""),
    # "what is the country of X"
    _r("country_of", rf"^(?:what|which)(?:'s| is) (?:the )?country of {E}$",
       "country", None, "\"what is the country of X\""),
    # "where is X" (answered with its country)
    _r("country_where", rf"^(?:where is|where's) {E}(?: located)?$",
       "country", None, "\"where is X\" (answered with its country)"),
    # "X is in which country"
    _r("country_inwhich", rf"^{E} is (?:a city )?in (?:what|which) country$",
       "country", None, "\"X is in which country\""),

    # ---- general fallbacks: any "<field word> of X" or "X's <field word>" anywhere
    # any question containing "<field> of X" (field read from the words)
    _r("generic_of", rf"^.*?\b(?:{FIELD_RE}) (?:of|in|for) {E}$",
       "generic", None, "any question containing \"<field> of X\" (field read from the words)"),
    # any question ending in "X's <field>"
    _r("generic_poss", rf"^.*?\b{POSS} (?:{FIELD_RE})$",
       "generic", None, "any question ending in \"X's <field>\""),
]


def field_from_match(m):
    """The field named by a FIELD_RE alternative inside a match, and the title/type
    word (for leader/subdivision)."""
    for name, _ in FIELD_WORDS:
        val = m.groupdict().get(f"f_{name}")
        if val:
            x = val if name in ("leader", "subdivision") else None
            return name, x
    return None, None


def match(question):
    """First rule matching the cleaned question -> (rule, field, entity, x) or None.
    field is resolved for generic rules; x is the captured title/type or None."""
    for rule in RULES:
        m = rule.pattern.match(question)
        if not m:
            continue
        g = m.groupdict()
        field, x = rule.field, g.get("x")
        if field in ("generic", FOLLOWUP_FIELD):
            field, x = field_from_match(m)
            if field is None:
                continue
        return rule, field, g.get("e"), x
    return None


def prefixes(field, entity, x=None):
    """Every prefix (as text) to try for a field and a normalised entity string."""
    out = []
    for tpl in TEMPLATES[field]:
        if "{x}" in tpl:
            if x:   # spellings as in the corpus ("governor-general", "vice president")
                xs = [x.replace("governor general", "governor-general")
                       .replace("vice-president", "vice president")]
            else:
                xs = LEADER_TITLES if field == "leader" else SUBDIVISION_TYPES
            out.extend(tpl.format(e=entity, x=v) for v in xs)
        else:
            out.append(tpl.format(e=entity))
    return out
