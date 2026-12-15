"""A command-line chatbot about countries and cities: ELIZA-style rules + the Milestone 2
5-gram model.

    python code/chatbot.py                               # talk to it (beam search, k = 5)
    python code/chatbot.py --gen 2 --k 10                # answer with best-of-10 sampling
    python code/chatbot.py --debug                       # also show prefixes and scores
    python code/chatbot.py --script questions.txt        # read the questions from a file

For every line: clean it, resolve pronouns to the last entity ("its", "there", ...),
match it against the ordered rules (rules.py), turn the captured entity into corpus tokens
(text.normalize_entity), build one or more declarative prefixes, generate a continuation
for each with the chosen generator, extract the answer (text.extract) and keep the most
confident one. The reply is "I'm not sure" when
  * a word of the entity is not in the model's vocabulary (it would become <unk>), or
  * the answer's confidence is below the threshold (see tune_threshold.py).
Lines that match no rule get one of a few canned ELIZA-style replies.
"""

import argparse
import math
import random
import re
import time

import rules
from generators import ALIASES, generate, token_logprobs
from generate import gen_choice, load
from text import (clean_question, detokenize, entity_variants, extract, format_number,
                  titlecase, type_ok)

# Chosen on held-out questions by code/tune_threshold.py (runs/tune_threshold.txt):
# mean natural-log probability per token of the answer span (the answer, the article
# before it and the token that ends it, usually ".").
DEFAULT_THRESHOLD = -1.42
MAX_PREFIXES = 3          # templates tried per question (the most probable prefixes)
ANSWER_MAX_LEN = 12       # an answer plus its full stop is short

FIELD_NAMES = {
    "capital": "capital", "largest_city": "largest city", "official_language":
    "official language", "currency": "currency", "population": "population", "area": "area",
    "leader": "leader", "government": "government", "demonym": "demonym",
    "calling_code": "calling code", "continent": "continent", "country": "country",
    "subdivision": "region", "elevation": "elevation",
}
NAME_FIELDS = {"capital", "largest_city", "official_language", "currency", "leader",
               "demonym", "continent", "country", "subdivision"}
PRONOUN_ENTITIES = {"it", "its", "there", "that", "this", "that place", "this place",
                    "that city", "this city", "that country", "this country", "they", "them"}

FALLBACKS = [
    "I can only talk about countries and cities: capitals, populations, areas, currencies, "
    "languages, leaders and more. Try asking \"What is the capital of Kenya?\"",
    "Hmm, I'm not sure what you mean. I know facts about places, for example "
    "\"How many people live in Calgary?\"",
    "Why do you ask about {topic}? I would rather tell you about geography. You could ask "
    "which country a city is in, or who its mayor is.",
    "Let's stick to places. Ask me about a country's currency, a city's elevation, or "
    "\"what's Japan's calling code?\"",
]
HELP_TEXT = ("Ask me about a country or a city: its capital, largest city, population, area, "
             "elevation, currency, official language, government, demonym, calling code, "
             "continent, country, state or province, and its mayor or president. "
             "Follow-ups like \"and its population?\" or \"what about France?\" work too.")


class Answer:
    def __init__(self, prefix, cont, words, score, entity):
        self.prefix, self.cont, self.words, self.score = prefix, cont, words, score
        self.entity = entity           # the corpus form of the entity in this prefix


def answer_span_logprobs(cont, answer):
    """ln P of the continuation's tokens up to the end of the answer plus the token that
    ends it ("." or </s>): for "the canadian dollar ." that is all four tokens."""
    n = len(answer)
    start = next((i for i in range(len(cont.words) - n + 1)
                  if cont.words[i:i + n] == answer), 0)
    return cont.logprobs[:min(start + n + 1, len(cont.logprobs))]


def confidence(lps):
    return sum(lps) / len(lps) if lps else -math.inf


class ChatBot:
    def __init__(self, model, gen="beam", k=5, seed=461, threshold=DEFAULT_THRESHOLD,
                 debug=False, out=print):
        self.model, self.gen, self.k = model, ALIASES.get(gen, gen), k
        self.rng = random.Random(seed)
        self.threshold, self.debug, self.out = threshold, debug, out
        self.last_entity = None        # corpus tokens of the last entity asked about
        self.last_field, self.last_x = None, None
        self.fallback_i = 0
        self.done = False              # set by "bye"
        # Milestone 4 instrumentation: every reply() fills self.trace (rule that fired,
        # field, entity, every prefix tried, outcome). With try_all_forms the entity
        # variants are all generated for even after a confident answer, so that the
        # evaluation can replay the threshold decision for any threshold.
        self.trace = None
        self.try_all_forms = False

    def reset(self):
        """Forget the conversation (evaluation questions are independent)."""
        self.last_entity, self.last_field, self.last_x = None, None, None
        self.fallback_i = 0
        self.done = False

    # ------------------------------------------------------------------ pronouns
    def resolve_pronouns(self, q):
        """"what is its capital" -> "what is canada's capital"; "how many people live
        there" -> "... live in canada"; "where is it" -> "where is canada"."""
        if not self.last_entity:
            return q
        e = " ".join(self.last_entity)
        q = re.sub(r"\b(?:its|their)\b(?=.)", f"{e}'s", q)
        q = re.sub(r"\b(?:in )?there$", f"in {e}", q)
        q = re.sub(r"\b(?:that|this) (?:place|city|country)\b", e, q)
        q = re.sub(r"\bit\b(?!')", e, q)
        return q

    # ------------------------------------------------------------------ main step
    def reply(self, line):
        self.trace = {"rule": None, "field": None, "entity": None, "x": None,
                      "outcome": "no_rule", "forms": [], "prefixes": []}
        q = clean_question(line.lstrip("﻿"))
        if not q:
            return "Ask me something about a country or a city."
        # The question as typed first ("and its population?" is a follow-up rule); only if
        # nothing matches, retry with pronouns replaced ("what is its capital?").
        hit = rules.match(q) or rules.match(self.resolve_pronouns(q))
        if hit is None:
            return self.fallback(q)
        rule, field, raw_entity, x = hit
        self.trace.update(rule=rule.name, field=field, entity=raw_entity, x=x,
                          outcome="no_model_call")
        if field == rules.GREETING:
            return "Hello! " + HELP_TEXT
        if field == rules.GOODBYE:
            self.done = True
            return "Goodbye! It was nice talking about the world with you."
        if field == rules.THANKS:
            return "You're welcome! Anything else about a country or a city?"
        if field == rules.HELP:
            return HELP_TEXT
        if field == rules.FOLLOWUP_ENTITY:
            if not self.last_field:
                return self.fallback(q)
            field, x = self.last_field, self.last_x
            self.trace.update(field=field, x=x)
        if raw_entity is None or raw_entity.strip() in PRONOUN_ENTITIES:
            if not self.last_entity:
                return "Which place do you mean? Ask me about a specific country or city."
            forms = [list(self.last_entity)]
        else:
            forms = entity_variants(raw_entity)
        if not forms:
            return self.fallback(q)
        return self.answer(field, forms, x, rule.name)

    def answer(self, field, forms, x, rule_name=""):
        """forms: the corpus forms the entity may have (text.entity_variants)."""
        self.last_entity, self.last_field, self.last_x = forms[0], field, x
        shown = titlecase(forms[0])
        what = x if field in ("leader", "subdivision") and x else FIELD_NAMES[field]
        known = [f for f in forms if all(w in self.model.lm.word2id for w in f)]
        if not known:
            # The prefix would contain <unk>: the model would complete "the capital of
            # <unk> is" with whatever follows rare words, so do not even try.
            oov = [w for w in forms[0] if w not in self.model.lm.word2id]
            self.log(f"[{rule_name}] entity {forms[0]} has out-of-vocabulary words {oov}")
            if self.trace is not None:
                self.trace["outcome"] = "oov_entity"
            return (f"I'm not sure. I don't think I have ever read about {shown}, "
                    f"so I can't tell you its {what}.")
        # Forms in order of likelihood; a variant ("the cook islands", "anaheim ,
        # california") is only tried when the forms before it gave no confident answer.
        best = None
        for form in known:
            cand = self.best_answer(field, [form], x, rule_name)
            if self.trace is not None:
                self.trace["forms"].append(cand)
            if cand and (best is None or cand.score > best.score):
                best = cand
            if best and best.score >= self.threshold and not self.try_all_forms:
                break
        best = self.decide(self.trace["forms"]) if self.try_all_forms else best
        if best is None or best.score < self.threshold:
            if self.trace is not None:
                self.trace["outcome"] = "low_confidence" if best else "no_typed_answer"
            return f"I'm not sure {'who' if field == 'leader' else 'what'} the {what} of {shown} is."
        if self.trace is not None:
            self.trace["outcome"] = "answered"
        self.last_entity = best.entity
        return self.say(field, best)

    def decide(self, form_answers, threshold=None):
        """The answer the loop above keeps for a given threshold, from the best answer of
        every entity form in order: forms are tried until one is confident enough."""
        threshold = self.threshold if threshold is None else threshold
        best = None
        for cand in form_answers:
            if cand and (best is None or cand.score > best.score):
                best = cand
            if best and best.score >= threshold:
                break
        return best

    def best_answer(self, field, forms, x, rule_name=""):
        """Generate for every candidate prefix; from each, take the best-ranked
        continuation whose extracted answer has the right type (a number for population,
        a name for a capital); return the most confident of those, or None."""
        best = None
        for entity, prefix in self.candidate_prefixes(field, forms, x):
            conts = generate(self.model, prefix, self.gen, k=self.k, rng=self.rng,
                             max_len=ANSWER_MAX_LEN, return_all=True)
            for rank, cont in enumerate(conts):
                words = extract(cont.words)
                if type_ok(field, words):
                    break
            else:
                self.log(f"[{rule_name}] {' '.join(prefix)} | no candidate of the right type "
                         f"(best: {conts[0].text()})")
                if self.trace is not None:
                    self.trace["prefixes"].append({
                        "prefix": " ".join(prefix), "cont": conts[0].text(),
                        "all_conts": [c.text() for c in conts], "answer": None, "score": None})
                continue
            score = confidence(answer_span_logprobs(cont, words))
            if self.trace is not None:
                self.trace["prefixes"].append({
                    "prefix": " ".join(prefix), "cont": cont.text(),
                    "all_conts": [c.text() for c in conts], "answer": " ".join(words),
                    "score": score})
            self.log(f"[{rule_name}] {' '.join(prefix)} | {cont.text()} -> {' '.join(words)}"
                     f"  conf {score:.2f}" + (f"  (candidate #{rank + 1})" if rank else ""))
            if best is None or score > best.score:
                best = Answer(prefix, cont, words, score, entity)
        return best

    def candidate_prefixes(self, field, forms, x):
        """(entity form, prefix tokens) pairs for every form and template; if there are
        more than MAX_PREFIXES, keep the ones the model finds most probable as the start
        of a sentence (a prefix never seen in training, like "the mayor of canada is" or
        "the population of anaheim , california is", is much less probable)."""
        cands = []
        for entity in forms:
            for p in rules.prefixes(field, " ".join(entity), x):
                cands.append((entity, p.split()))
        if len(cands) > MAX_PREFIXES:
            cands.sort(key=lambda c: -sum(token_logprobs(self.model, [], c[1])))
            cands = cands[:MAX_PREFIXES]
        return cands

    def say(self, field, best):
        """Turn the prefix + answer back into a sentence, nicely capitalised."""
        ans = best.words
        if field in NAME_FIELDS:
            shown_ans = titlecase(ans)
        else:
            shown_ans = detokenize([format_number(w) for w in ans])
        prefix = " ".join(best.prefix)
        e = " ".join(best.entity)
        head = prefix.replace(e, titlecase(best.entity), 1) if e in prefix else prefix
        head = detokenize(head.split())
        if field == "currency" and best.cont.words[:1] == ["the"]:
            shown_ans = "the " + shown_ans
        sentence = f"{head} {shown_ans}."
        return sentence[:1].upper() + sentence[1:]

    def fallback(self, q):
        if self.trace is not None and self.trace["rule"] is not None:
            self.trace["outcome"] = "fallback"
        msg = FALLBACKS[self.fallback_i % len(FALLBACKS)]
        self.fallback_i += 1
        return msg.format(topic=f"\"{q}\"")

    def log(self, msg):
        if self.debug:
            self.out("    " + msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", type=gen_choice, default="beam",
                    help="1|sample, 2|bestofk, 3|beam (default beam)")
    ap.add_argument("--k", type=int, default=5,
                    help="gen2: number of samples; gen3: beam width (default 5)")
    ap.add_argument("--seed", type=int, default=461, help="random seed (gen1/gen2)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"confidence threshold, mean ln P per answer token (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--script", help="read questions from this file (one per line) and "
                                     "print them with the replies, like a transcript")
    ap.add_argument("--debug", action="store_true", help="show prefixes, continuations, scores")
    args = ap.parse_args()

    print("Loading the language model (about 20 seconds)...", flush=True)
    t0 = time.time()
    model = load()
    bot = ChatBot(model, args.gen, args.k, args.seed, args.threshold, args.debug)
    print(f"Ready in {time.time() - t0:.0f}s (generator {bot.gen}, k = {args.k}, "
          f"threshold {args.threshold}). Type 'bye' to quit.\n")
    print("Bot: Hello! I can answer questions about countries and cities.")

    if args.script:
        with open(args.script, encoding="utf-8-sig") as f:
            lines = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
    else:
        lines = None
    i = 0
    while True:
        if lines is not None:
            if i == len(lines):
                break
            line = lines[i]
            i += 1
            print(f"You: {line}")
        else:
            try:
                line = input("You: ")
            except EOFError:
                break
        print(f"Bot: {bot.reply(line)}\n", flush=True)
        if bot.done:
            break


if __name__ == "__main__":
    main()
