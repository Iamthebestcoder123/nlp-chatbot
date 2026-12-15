"""Evaluation 1: generation, measured by perplexity.

    python code/eval_generation.py --part weights   # -> runs/eval1_weights.txt (+ _rows.tsv)
    python code/eval_generation.py --part k         # -> runs/eval1_k.txt (+ _rows.tsv)

Part "weights": dev perplexity (data/corpus/dev.all.txt, the Milestone 2 dev split) of the
interpolation weights chosen in Milestone 2 and of alternative settings, then what each
setting does to continuations of fact prefixes (beam search, width 5, the chatbot's
generator): does the answer come out, how often is the continuation a generic phrase.

Part "k": a fixed set of fact-sentence prefixes cut before the answer, mostly from the
held-out (test) split. For each prefix:
  * gen2, best of k: 50 seeded gen1 draws; best-of-k for k in 1, 5, 10, 20, 50 is the
    lowest-perplexity draw among the FIRST k draws (nested, so every k sees the same
    draws: common random numbers), and its running time is the time of those k draws;
  * gen3, beam search with width 1, 3, 5, 10 (each run and timed separately).
Every continuation's perplexity is computed under the same model that generated it
(exp of minus the mean ln P of its generated tokens, </s> included).

Every continuation is written to a _rows.tsv file (one row per prefix x generator x
parameter), and the summary tables to stdout.
"""

import argparse
import csv
import math
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict

from generate import ROOT, load
from generators import beam_search, sample_binning, token_logprobs
from interpolation import BucketedWeights, FixedWeights, collect_rows, logprob_rows, perplexity
from model import InterpolatedLM
from ngram_lm import read_sentences
from text import extract, type_ok

FACTS = os.path.join(ROOT, "data", "corpus", "facts.tsv")
DEV = os.path.join(ROOT, "data", "corpus", "dev.all.txt")
RUNS = os.path.join(ROOT, "runs")
MAX_LEN = 12                 # the chatbot's ANSWER_MAX_LEN
SEED = 461
KS_BESTOF = [1, 5, 10, 20, 50]
KS_BEAM = [1, 3, 5, 10]
ARTICLES = {"the", "a", "an"}

FIELD_PREFIX = {
    "capital": "capital", "largest_city": "largest city", "official_language":
    "official language", "currency": "currency", "population": "population", "area": "area",
    "government": "government", "demonym": "demonym", "calling_code": "calling code",
    "continent": "continent", "country": "country", "elevation": "elevation",
}


# ---------------------------------------------------------------------- prefixes
def fact_prefixes():
    """Every fact sentence 'the F of E is ANSWER .' -> (split, field, prefix, gold)."""
    out = []
    with open(FACTS, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            s = row["sentence"]
            if not s.endswith(" ."):
                continue
            field = row["field"]
            if field in ("leader", "subdivision"):
                m = re.match(r"^(the .+? of .+? is) (.+) \.$", s)
            elif field in FIELD_PREFIX:
                m = re.match(rf"^(the {FIELD_PREFIX[field]} of .+? is) (.+) \.$", s)
            else:
                m = None
            if not m:
                continue                       # "aba is a city in nigeria ." etc.
            gold = m.group(2).split()
            if gold[0] in ARTICLES and len(gold) > 1:
                gold = gold[1:]
            out.append((row["split"], field, m.group(1), " ".join(gold)))
    return out


def choose(items, n, rng):
    """n items, as evenly spread over fields as possible (round robin, seeded)."""
    by_field = defaultdict(list)
    for it in items:
        by_field[it[1]].append(it)
    for v in by_field.values():
        rng.shuffle(v)
    out, fields = [], sorted(by_field)
    while len(out) < n and any(by_field.values()):
        for fl in fields:
            if by_field[fl] and len(out) < n:
                out.append(by_field[fl].pop())
    return out


def prefix_set(model, n_test, n_train, seed=SEED):
    """Held-out (test split) and training prefixes whose words are all in the vocabulary
    (the chatbot never generates for an out-of-vocabulary entity), deduplicated."""
    rng = random.Random(seed)
    seen, test, train = set(), [], []
    for it in fact_prefixes():
        if it[2] in seen or not all(w in model.lm.word2id for w in it[2].split()):
            continue
        seen.add(it[2])
        (test if it[0] == "test" else train if it[0] == "train" else []).append(it)
    return choose(test, n_test, rng) + choose(train, n_train, rng)


# ---------------------------------------------------------------------- helpers
def answer_of(field, cont):
    words = extract(cont.words)
    return " ".join(words) if type_ok(field, words) else ""


def ppl_under(model, prefix, cont):
    """Perplexity of a continuation (its words and its </s>, if any) under another model,
    e.g. a continuation generated with alternative weights, scored by the final model."""
    toks = cont.words + (["</s>"] if cont.finished else [])
    lps = token_logprobs(model, prefix.split(), toks)
    return math.exp(-sum(lps) / len(lps)) if lps else math.inf


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(path, ROOT)} ({len(rows)} rows)")


def generic_conts(rows, min_prefixes=3):
    """Continuations produced for >= min_prefixes different prefixes: generic phrases."""
    by_text = defaultdict(set)
    for r in rows:
        by_text[r["continuation"]].add(r["prefix"])
    return {t for t, ps in by_text.items() if len(ps) >= min_prefixes}


# ---------------------------------------------------------------------- part: weights
def weight_settings(model):
    import json
    with open(os.path.join(ROOT, "data", "model", "weights.json"), encoding="utf-8") as f:
        glob = json.load(f)["global"]["lambdas"]
    # BucketedWeights with an empty table renormalises the fallback vector over the orders
    # whose context was seen, so every alternative is a proper distribution like the final one.
    def renorm(lams):
        return BucketedWeights({}, FixedWeights(lams))
    return [
        ("A. context-dependent EM (Milestone 2 final, chosen)", model.weights),
        ("B. one global EM vector (renormalised)", renorm(glob)),
        ("C. uniform 0.2 each (renormalised)", renorm([0.2] * 5)),
        ("D. high orders first: l1..l5 = .05 .10 .15 .30 .40", renorm([0.05, 0.10, 0.15, 0.30, 0.40])),
        ("E. low orders first:  l1..l5 = .40 .30 .15 .10 .05", renorm([0.40, 0.30, 0.15, 0.10, 0.05])),
    ]


def part_weights(model, args):
    settings = weight_settings(model)
    t0 = time.time()
    dev = read_sentences(DEV)
    rows = collect_rows(model.lm, dev)
    print(f"dev: {len(dev):,} sentences, {len(rows):,} predicted tokens "
          f"(collected in {time.time() - t0:.0f}s)\n")
    print("## Dev perplexity per weight setting\n")
    print("| Setting | Dev perplexity |\n| :- | -: |")
    ppl = {}
    for name, w in settings:
        ppl[name] = perplexity(logprob_rows(rows, w))
        print(f"| {name} | {ppl[name]:.2f} |", flush=True)
    raw_glob = FixedWeights(settings[1][1].fallback.lambdas)
    print(f"| (B without renormalising, as reported in Milestone 2) | "
          f"{perplexity(logprob_rows(rows, raw_glob)):.2f} |")
    del rows

    prefixes = prefix_set(model, args.n_test_w, args.n_train_w)
    print(f"\n## Continuations per weight setting (beam search, width 5, max {MAX_LEN} tokens)\n")
    print(f"{len(prefixes)} prefixes: {sum(p[0] == 'test' for p in prefixes)} held-out (test split), "
          f"{sum(p[0] == 'train' for p in prefixes)} training facts\n")
    out_rows = []
    for name, w in settings:
        m = InterpolatedLM(model.lm, w)
        t = time.time()
        for split, field, prefix, gold in prefixes:
            cont = beam_search(m, m.lm.encode(prefix.split()), k=5, max_len=MAX_LEN)
            ans = answer_of(field, cont)
            out_rows.append({"setting": name[:2].strip(". "), "split": split, "field": field,
                             "prefix": prefix, "gold": gold, "continuation": cont.text(),
                             "ppl_own": f"{cont.perplexity:.3f}",
                             "ppl_final": f"{ppl_under(model, prefix, cont):.3f}",
                             "answer": ans, "correct": int(ans == gold)})
        print(f"  {name}: {time.time() - t:.0f}s", flush=True)
    write_rows(os.path.join(RUNS, "eval1_weights_rows.tsv"), out_rows)

    generic = generic_conts(out_rows)
    print("\n| Setting | Dev PPL | Train facts: answer correct | Held-out: answer correct | "
          "Typed answer extracted | Generic continuation* | Median cont. PPL (own model) |")
    print("| :- | -: | -: | -: | -: | -: | -: |")
    for name, _ in settings:
        key = name[:2].strip(". ")
        rs = [r for r in out_rows if r["setting"] == key]
        tr = [r for r in rs if r["split"] == "train"]
        te = [r for r in rs if r["split"] == "test"]
        print(f"| {name} | {ppl[name]:.2f} | {sum(r['correct'] for r in tr)}/{len(tr)} | "
              f"{sum(r['correct'] for r in te)}/{len(te)} | "
              f"{sum(bool(r['answer']) for r in rs)}/{len(rs)} | "
              f"{sum(r['continuation'] in generic for r in rs)}/{len(rs)} | "
              f"{statistics.median(float(r['ppl_own']) for r in rs):.2f} |")
    print("\n* produced (by any setting) for >= 3 different prefixes")
    print("\nMost frequent continuations per setting:")
    for name, _ in settings:
        key = name[:2].strip(". ")
        c = Counter(r["continuation"] for r in out_rows if r["setting"] == key)
        print(f"  {key}: " + "; ".join(f"{t} x{n}" for t, n in c.most_common(4)))
    print("\nExamples (training-fact prefixes), one column per setting:")
    keys = [n[:2].strip(". ") for n, _ in settings]
    by = {(r["setting"], r["prefix"]): r for r in out_rows}
    for split, field, prefix, gold in [p for p in prefixes if p[0] == "train"][:14]:
        print(f"  {prefix}  [gold: {gold}]")
        for k in keys:
            r = by[(k, prefix)]
            print(f"     {k}: {r['continuation']}  (PPL {float(r['ppl_own']):.2f})"
                  + ("  OK" if r["correct"] else ""))


# ---------------------------------------------------------------------- part: k
def part_k(model, args):
    prefixes = prefix_set(model, args.n_test, args.n_train)
    print(f"{len(prefixes)} prefixes: {sum(p[0] == 'test' for p in prefixes)} held-out (test split), "
          f"{sum(p[0] == 'train' for p in prefixes)} training facts; fields: "
          + ", ".join(f"{k} {v}" for k, v in sorted(Counter(p[1] for p in prefixes).items())))
    print(f"max length {MAX_LEN} tokens, seed {SEED}\n", flush=True)
    rows = []
    t_all = time.time()
    # warm up the lazily built follower index so the first prefix is not charged for it
    beam_search(model, model.lm.encode("the capital of".split()), k=2, max_len=2)
    for i, (split, field, prefix, gold) in enumerate(prefixes):
        ids = model.lm.encode(prefix.split())
        rng = random.Random(f"{SEED}:{prefix}")
        draws, times = [], []
        for _ in range(max(KS_BESTOF)):
            t = time.perf_counter()
            draws.append(sample_binning(model, ids, rng, MAX_LEN))
            times.append(time.perf_counter() - t)
        for k in KS_BESTOF:
            best = min(draws[:k], key=lambda c: c.perplexity)   # ties: earliest draw
            rows.append(row("bestofk", k, split, field, prefix, gold, best, sum(times[:k])))
        for k in KS_BEAM:
            t = time.perf_counter()
            best = beam_search(model, ids, k=k, max_len=MAX_LEN)
            rows.append(row("beam", k, split, field, prefix, gold, best, time.perf_counter() - t))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(prefixes)} prefixes ({time.time() - t_all:.0f}s)", flush=True)
    write_rows(os.path.join(RUNS, "eval1_k_rows.tsv"), rows)
    summarise_k(rows)


def row(gen, k, split, field, prefix, gold, cont, secs):
    ans = answer_of(field, cont)
    return {"generator": gen, "k": k, "split": split, "field": field, "prefix": prefix,
            "gold": gold, "continuation": cont.text(), "n_tokens": cont.n_scored,
            "finished": int(cont.finished), "ppl": f"{cont.perplexity:.4f}",
            "seconds": f"{secs:.3f}", "answer": ans, "correct": int(ans == gold)}


def summarise_k(rows):
    generic = generic_conts(rows)
    for split_name, keep in (("all prefixes", lambda r: True),
                             ("held-out (test split) prefixes", lambda r: r["split"] == "test"),
                             ("training-fact prefixes", lambda r: r["split"] == "train")):
        print(f"\n## Mean perplexity of the continuations vs. k: {split_name}\n")
        print("| Generator | k | Mean PPL | Median PPL | Mean tokens | Finished (</s>) | "
              "Mean seconds / prefix | Typed answer | Correct answer | Generic* |")
        print("| :- | -: | -: | -: | -: | -: | -: | -: | -: | -: |")
        for gen, ks in (("bestofk", KS_BESTOF), ("beam", KS_BEAM)):
            for k in ks:
                rs = [r for r in rows if r["generator"] == gen and int(r["k"]) == k and keep(r)]
                if not rs:
                    continue
                ppl = [float(r["ppl"]) for r in rs]
                n = len(rs)
                print(f"| {'gen2 best-of-k' if gen == 'bestofk' else 'gen3 beam'} | {k} | "
                      f"{statistics.mean(ppl):.2f} | {statistics.median(ppl):.2f} | "
                      f"{statistics.mean(int(r['n_tokens']) for r in rs):.1f} | "
                      f"{sum(int(r['finished']) for r in rs) / n:.0%} | "
                      f"{statistics.mean(float(r['seconds']) for r in rs):.2f} | "
                      f"{sum(bool(r['answer']) for r in rs) / n:.0%} | "
                      f"{sum(int(r['correct']) for r in rs)}/{n} | "
                      f"{sum(r['continuation'] in generic for r in rs) / n:.0%} |")
    print("\n* the same continuation was produced for >= 3 different prefixes")

    print("\n## Low perplexity, useless answer: the most frequent continuations (all settings)\n")
    c = Counter(r["continuation"] for r in rows)
    ppl_of = {r["continuation"]: float(r["ppl"]) for r in rows}
    for t, n in c.most_common(12):
        ps = {r["prefix"] for r in rows if r["continuation"] == t}
        print(f"  x{n:3d} over {len(ps):2d} prefixes  PPL {ppl_of[t]:6.2f}  {t}")
    print("\nLowest-perplexity wrong continuations (beam width 10):")
    worst = sorted((r for r in rows if r["generator"] == "beam" and int(r["k"]) == 10
                    and not int(r["correct"])), key=lambda r: float(r["ppl"]))[:12]
    for r in worst:
        print(f"  PPL {float(r['ppl']):5.2f}  {r['prefix']} | {r['continuation']}   [gold: {r['gold']}]")
    print("\nLowest-perplexity continuation of all (any generator, any k):")
    for r in sorted(rows, key=lambda r: float(r["ppl"]))[:6]:
        print(f"  PPL {float(r['ppl']):5.2f}  {r['generator']} k={r['k']}  {r['prefix']} | "
              f"{r['continuation']}   [gold: {r['gold']}]")
    print("\nPer prefix, does a larger k ever give a higher-perplexity continuation?")
    for gen, ks in (("bestofk", KS_BESTOF), ("beam", KS_BEAM)):
        by = defaultdict(dict)
        for r in rows:
            if r["generator"] == gen:
                by[r["prefix"]][int(r["k"])] = float(r["ppl"])
        worse = sum(1 for d in by.values() for a, b in zip(ks, ks[1:]) if d[b] > d[a] + 1e-9)
        print(f"  {gen}: {worse} of {len(by) * (len(ks) - 1)} (prefix, k -> next k) steps got worse")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["weights", "k", "summary"], required=True)
    ap.add_argument("--n-test", type=int, default=100, help="held-out prefixes (part k)")
    ap.add_argument("--n-train", type=int, default=20, help="training-fact prefixes (part k)")
    ap.add_argument("--n-test-w", type=int, default=40, help="held-out prefixes (part weights)")
    ap.add_argument("--n-train-w", type=int, default=60, help="training prefixes (part weights)")
    args = ap.parse_args()
    if args.part == "summary":         # re-print the k tables from the saved rows
        with open(os.path.join(RUNS, "eval1_k_rows.tsv"), encoding="utf-8") as f:
            summarise_k(list(csv.DictReader(f, delimiter="\t")))
        return
    t0 = time.time()
    model = load()
    print(f"model loaded in {time.time() - t0:.0f}s\n", flush=True)
    (part_weights if args.part == "weights" else part_k)(model, args)
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
