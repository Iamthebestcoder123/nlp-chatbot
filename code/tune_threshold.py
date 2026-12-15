"""Choose the confidence threshold on held-out fact questions, then evaluate it once.

Every Milestone 1 fact sentence "PREFIX ANSWER ." (data/corpus/facts.tsv) becomes a
question (field, entity, title/type, gold answer) that is answered exactly as the chatbot
does (ChatBot.best_answer: every template of the field, type check, most confident
prefix). A question counts as correct when the extracted answer equals the gold answer
(leading article dropped on both sides).

Questions come from two kinds of facts:
  * train facts: the model has seen the sentence, so it should usually be right;
  * dev / test facts: pages held out of training, so the model mostly cannot know the
    answer (it may still have read it in another page's prose).
The tuning set is TUNE_N train + TUNE_N dev questions; the evaluation set is EVAL_N other
train + EVAL_N test questions. For every candidate score (mean / sum / min log prob of the
answer span, log prob of its first token) the threshold that maximises the accuracy of the
answer-or-abstain decision on the tuning set is chosen, and reported on the evaluation set.

    python code/tune_threshold.py                 # beam search, k = 5 (the chatbot default)
    python code/tune_threshold.py --gen 2 --k 10
"""

import argparse
import csv
import math
import os
import random
import re
import time

from chatbot import ChatBot, answer_span_logprobs
from generate import ROOT, gen_choice, load

FACTS = os.path.join(ROOT, "data", "corpus", "facts.tsv")
TUNE_N, EVAL_N = 200, 200

FIELD_PREFIX = {
    "capital": "capital", "largest_city": "largest city", "official_language":
    "official language", "currency": "currency", "population": "population", "area": "area",
    "government": "government", "demonym": "demonym", "calling_code": "calling code",
    "continent": "continent", "country": "country", "elevation": "elevation",
}
ARTICLES = {"the", "a", "an"}


def parse_fact(field, sentence):
    """'the capital of canada is ottawa .' -> (entity tokens, x, gold tokens) or None."""
    toks = sentence.split()
    if toks[-1] != ".":
        return None
    s = " ".join(toks[:-1])
    if field == "country":
        m = re.match(r"^(?P<e>.+?) is a city in (?P<a>.+)$", s)
        if m:
            return None                      # same fact as "the country of X is": skip
    if field in ("leader", "subdivision"):
        m = re.match(r"^the (?P<x>.+?) of (?P<e>.+?) is (?P<a>.+)$", s)
    elif field in FIELD_PREFIX:
        m = re.match(rf"^the {FIELD_PREFIX[field]} of (?P<e>.+?) is (?P<a>.+)$", s)
    else:
        m = None
    if not m:
        return None                          # e.g. "ottawa is the capital of canada ."
    gold = m.group("a").split()
    if gold[0] in ARTICLES and len(gold) > 1:
        gold = gold[1:]
    return m.group("e").split(), m.groupdict().get("x"), gold


def questions():
    by_split = {"train": [], "dev": [], "test": []}
    with open(FACTS, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            q = parse_fact(row["field"], row["sentence"])
            if q:
                by_split[row["split"]].append((row["field"],) + q)
    return by_split


SCORES = {
    "mean": lambda lps: sum(lps) / len(lps),
    "sum": sum,
    "min": min,
    "first": lambda lps: lps[0],
}


def run(bot, items, label):
    rows = []
    t0 = time.time()
    for i, (field, entity, x, gold) in enumerate(items):
        oov = [w for w in entity if w not in bot.model.lm.word2id]
        best = None if oov else bot.best_answer(field, [entity], x)
        if best is None:
            rows.append({"field": field, "entity": " ".join(entity), "gold": " ".join(gold),
                         "answer": "", "correct": False, "lps": None, "oov": bool(oov)})
            continue
        lps = answer_span_logprobs(best.cont, best.words)
        rows.append({"field": field, "entity": " ".join(entity), "gold": " ".join(gold),
                     "answer": " ".join(best.words), "correct": best.words == gold,
                     "lps": lps, "oov": False})
        if (i + 1) % 25 == 0:
            print(f"  {label}: {i + 1}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    return rows


def decide(rows, metric, thr):
    """Counts of (answered & correct, answered & wrong, abstained & correct, abstained & wrong)."""
    ac = aw = sc = sw = 0
    for r in rows:
        answered = r["lps"] is not None and SCORES[metric](r["lps"]) >= thr
        if answered:
            ac += r["correct"]
            aw += not r["correct"]
        else:
            sc += r["correct"]
            sw += not r["correct"]
    return ac, aw, sc, sw


def best_threshold(rows, metric):
    values = sorted({SCORES[metric](r["lps"]) for r in rows if r["lps"] is not None})
    cands = [-math.inf] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [math.inf]
    best = None
    for thr in cands:
        ac, aw, sc, sw = decide(rows, metric, thr)
        acc = (ac + sw) / len(rows)
        if best is None or acc > best[0] + 1e-12:
            best = (acc, thr)
    return best


def report(rows, metric, thr, title):
    ac, aw, sc, sw = decide(rows, metric, thr)
    n = len(rows)
    answered = ac + aw
    print(f"  {title}: {n} questions, {sum(r['correct'] for r in rows)} answerable correctly "
          f"by the generator")
    print(f"    decision accuracy (answer if right, abstain if wrong): {(ac + sw) / n:.3f}")
    print(f"    answered {answered} ({answered / n:.0%}); precision of answers "
          f"{ac / answered if answered else 0:.3f}; correct answers lost by abstaining {sc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", type=gen_choice, default="beam")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=461)
    args = ap.parse_args()

    qs = questions()
    rng = random.Random(args.seed)
    train = rng.sample(qs["train"], TUNE_N + EVAL_N)
    tune = train[:TUNE_N] + rng.sample(qs["dev"], TUNE_N)
    test = train[TUNE_N:] + rng.sample(qs["test"], EVAL_N)
    print(f"questions parsed from facts.tsv: train {len(qs['train'])}, dev {len(qs['dev'])}, "
          f"test {len(qs['test'])}; generator {args.gen}, k = {args.k}, seed {args.seed}")

    t0 = time.time()
    model = load()
    bot = ChatBot(model, args.gen, args.k, args.seed)
    print(f"model loaded in {time.time() - t0:.0f}s")
    tune_rows = run(bot, tune, "tune")
    test_rows = run(bot, test, "eval")

    print("\nAccuracy of the generator + extraction alone (no threshold):")
    for name, rows in (("tune/train", tune_rows[:TUNE_N]), ("tune/dev", tune_rows[TUNE_N:]),
                       ("eval/train", test_rows[:EVAL_N]), ("eval/test", test_rows[EVAL_N:])):
        oov = sum(r["oov"] for r in rows)
        none = sum(1 for r in rows if r["lps"] is None and not r["oov"])
        print(f"  {name:11} {sum(r['correct'] for r in rows):3d}/{len(rows)} correct"
              f"   ({oov} with an out-of-vocabulary entity, {none} with no answer of the "
              f"right type)")

    print("\nThreshold per score, chosen on the tuning set:")
    chosen = {}
    for metric in SCORES:
        acc, thr = best_threshold(tune_rows, metric)
        chosen[metric] = (acc, thr)
        print(f"  {metric:5}: threshold {thr:8.3f}   tuning decision accuracy {acc:.3f}")
    metric = max(chosen, key=lambda m: chosen[m][0])
    thr = chosen[metric][1]
    print(f"\nBest score: {metric}, threshold {thr:.3f}")
    report(tune_rows, metric, thr, "tuning set")
    report(test_rows, metric, thr, "evaluation set (train + test facts, not used to tune)")
    for m in SCORES:
        if m != metric:
            a, b, c, d = decide(test_rows, m, chosen[m][1])
            print(f"    (for comparison, {m} on the evaluation set: decision accuracy "
                  f"{(a + d) / len(test_rows):.3f})")

    print("\nScore distribution on the tuning set (mean ln P of the answer span):")
    for lo in [x / 4 for x in range(-16, 1)]:
        hi = lo + 0.25
        c = sum(1 for r in tune_rows if r["lps"] and lo <= SCORES["mean"](r["lps"]) < hi
                and r["correct"])
        w = sum(1 for r in tune_rows if r["lps"] and lo <= SCORES["mean"](r["lps"]) < hi
                and not r["correct"])
        if c or w:
            print(f"  [{lo:5.2f}, {hi:5.2f})  correct {'#' * c:<30} {c:3d}   wrong {'.' * w} {w}")

    print("\nExamples (evaluation set):")
    for r in test_rows[:12] + test_rows[EVAL_N:EVAL_N + 12]:
        sc = (f"{SCORES[metric](r['lps']):6.2f}" if r["lps"] else
              "   oov" if r["oov"] else "  none")    # none: no candidate of the right type
        print(f"  {'OK ' if r['correct'] else 'BAD'} {sc}  {r['field']:17} {r['entity'][:25]:25} "
              f"gold: {r['gold'][:30]:30} got: {r['answer'][:30]}")


if __name__ == "__main__":
    main()
