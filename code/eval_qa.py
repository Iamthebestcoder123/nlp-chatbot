"""Evaluation 2: question answering on the gold set.

    python code/eval_qa.py run --gen beam --k 5          # -> runs/eval2_rows_beam_k5.tsv
    python code/eval_qa.py run --gen bestofk --k 10
    python code/eval_qa.py run --gen sample
    python code/eval_qa.py run --gen beam --k 5 --set tune  # the threshold-tuning set
    python code/eval_qa.py report                         # -> runs/eval2_report.txt (no model)

"run" asks the instrumented chatbot (code/chatbot.py) every question of a set, each in a
fresh conversation, and saves one row per question: the rule that fired (or none), the
field and entity it captured, how the reply ended (answered / low confidence / no answer
of the right type / out-of-vocabulary entity / no rule), and the best answer of every
entity form with its confidence. The chatbot runs with its threshold set to the highest
threshold of the sweep, so it generates for exactly the forms a run at that threshold
would; ChatBot.decide() then replays the answer-or-abstain decision for every lower
threshold from the saved rows, which gives the same answer a separate run would give
(exactly for beam search; for the sampling generators the random draws would differ).

"report" reads the saved rows and prints: precision / recall / accuracy per generator,
threshold and baseline, broken down by question type and by train vs held-out entity;
the threshold sweep; the threshold chosen on the tuning set; the rule table; the error
analysis with one real example per category.

Counting (assignment definitions). A question "should be answered" when its answer is in
the corpus (gold column answer_in_corpus = yes), whether its entity is in the training
split or held out.
    TP  answered and the answer matches the gold answer
    FP  answered and wrong, including any answer to a question that should be declined
    FN  abstained on a question whose answer is in the corpus
    TN  abstained on a question that should be declined
An abstention is any reply that is not an answer: "I'm not sure ...", the no-rule
fallback, "which place do you mean?".
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict

import rules
from chatbot import DEFAULT_THRESHOLD, ChatBot
from generate import ROOT, gen_choice
from text import NOT_A_NAME, tokenize, type_ok

GOLD = {"gold": os.path.join(ROOT, "data", "gold", "gold.csv"),
        "tune": os.path.join(ROOT, "data", "gold", "tune.csv")}
FACTS = os.path.join(ROOT, "data", "corpus", "facts.tsv")
TRAIN_TEXT = os.path.join(ROOT, "data", "corpus", "train.all.txt")
RUNS = os.path.join(ROOT, "runs")

# The thresholds compared (mean ln P per answer-span token); -inf = always answer when
# some candidate of the right type exists. -1.42 is the Milestone 3 threshold.
THRESHOLDS = [-1.0, -1.2, DEFAULT_THRESHOLD, -1.6, -1.8, -2.0, -math.inf]
ANSWERED = "answered"


# ---------------------------------------------------------------------- normalisation
ARTICLES = {"the", "a", "an"}
DROP = {".", ",", ";", ":", "!", "?", "%", "'", '"', "-"}
UNIT_SYNONYMS = {("square", "kilometers"): ("square", "kilometres"), ("km2",): ("square", "kilometres"),
                 ("km²",): ("square", "kilometres"), ("sq", "km"): ("square", "kilometres"),
                 ("meters",): ("metres",), ("m",): ("metres",), ("meter",): ("metres",),
                 ("metre",): ("metres",)}


def normalize_answer(s):
    """The one function every produced and gold answer goes through before comparison.
      * Unicode NFC, lowercase, curly quotes and dashes unified (text.tokenize);
      * thousands separators removed (1,306,784 -> 1306784), a leading "+" on a number
        dropped (+1 -> 1); numbers are otherwise compared as written (25 != 25.0);
      * tokenised like the corpus ("people's" -> people 's);
      * punctuation tokens dropped, a final "." of a token dropped ("st." = "st");
        the articles "the", "a", "an" dropped everywhere;
      * unit spellings unified (km2, square kilometers -> square kilometres; m, meters ->
        metres).
    The result is a tuple of tokens and two answers match only if the tuples are EQUAL:
    no partial credit for multi-word answers ("maltese" does not match "maltese , english
    and maltese sign language"), no synonyms, no fuzzy matching."""
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"(?<!\w)\+(?=\d)", "", s)
    toks = [t.rstrip(".") if len(t) > 1 else t for t in tokenize(s)]   # "ottawa." / "st."
    toks = [t for t in toks if t not in DROP and t not in ARTICLES]
    out, i = [], 0
    while i < len(toks):
        for n in (2, 1):
            key = tuple(toks[i:i + n])
            if len(key) == n and key in UNIT_SYNONYMS:
                out.extend(UNIT_SYNONYMS[key])
                i += n
                break
        else:
            out.append(toks[i])
            i += 1
    return tuple(out)


def matches(answer, gold):
    a, g = normalize_answer(answer), normalize_answer(gold)
    return bool(a) and a == g


# ---------------------------------------------------------------------- run
def load_gold(name):
    with open(GOLD[name], encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rows_path(gen, k, set_name):
    kk = "" if gen == "sample" else f"_k{k}"
    return os.path.join(RUNS, f"eval2{'' if set_name == 'gold' else '_' + set_name}_rows_{gen}{kk}.tsv")


def form_json(cand):
    if cand is None:
        return None
    return {"score": cand.score, "answer": " ".join(cand.words), "prefix": " ".join(cand.prefix),
            "cont": cand.cont.text(), "entity": " ".join(cand.entity)}


def run(args):
    from generate import load
    gold = load_gold(args.set)
    sha = hashlib.sha256(open(GOLD[args.set], "rb").read()).hexdigest()[:16]
    print(f"{args.set} set: {len(gold)} questions (sha256 {sha}); generator {args.gen}, "
          f"k = {args.k}, seed {args.seed}", flush=True)
    t0 = time.time()
    model = load()
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
    bot = ChatBot(model, args.gen, args.k, args.seed, threshold=max(THRESHOLDS))
    out = []
    t_all = time.time()
    for i, g in enumerate(gold):
        bot.reset()
        t = time.perf_counter()
        reply = bot.reply(g["question"])
        secs = time.perf_counter() - t
        tr = bot.trace
        out.append({
            "id": g["id"], "question": g["question"], "generator": bot.gen,
            "k": "" if bot.gen == "sample" else args.k, "seed": args.seed,
            "rule": tr["rule"] or "", "field": tr["field"] or "", "x": tr["x"] or "",
            "entity": tr["entity"] or "", "outcome": tr["outcome"],
            "reply_at_max_threshold": reply, "seconds": f"{secs:.2f}",
            "forms": json.dumps([form_json(c) for c in tr["forms"]], ensure_ascii=False),
            "prefixes": json.dumps(tr["prefixes"], ensure_ascii=False),
        })
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(gold)} ({time.time() - t_all:.0f}s)", flush=True)
    path = rows_path(bot.gen, args.k, args.set)
    os.makedirs(RUNS, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter="\t")
        w.writeheader()
        w.writerows(out)
    print(f"wrote {os.path.relpath(path, ROOT)}; {time.time() - t_all:.0f}s for "
          f"{len(gold)} questions")


# ---------------------------------------------------------------------- decisions
class Forms:
    """Replays ChatBot.decide() on saved form answers."""
    def __init__(self, d):
        self.score, self.words = d["score"], d["answer"].split()
        self.d = d


def decide(row, thr):
    """(answer string or None, best form dict or None) for one saved row at threshold thr."""
    if row["outcome"] not in (ANSWERED, "low_confidence"):
        return None, None
    forms = [Forms(d) if d else None for d in json.loads(row["forms"])]
    best = None
    for cand in forms:
        if cand and (best is None or cand.score > best.score):
            best = cand
        if best and best.score >= thr:
            break
    if best is None or best.score < thr:
        return None, best.d if best else None
    return best.d["answer"], best.d


def outcome(g, answer):
    should = g["answer_in_corpus"] == "yes"
    if answer is None:
        return "FN" if should else "TN"
    return "TP" if should and matches(answer, g["gold_answer"]) else "FP"


def prf(outs):
    c = Counter(outs)
    tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    n = tp + fp + fn + tn
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    a = (tp + tn) / n if n else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "n": n, "P": p, "R": r, "A": a}


def fmt(m):
    return (f"{m['P']:.3f} | {m['R']:.3f} | {m['A']:.3f} | {m['TP']} | {m['FP']} | "
            f"{m['FN']} | {m['TN']}")


HEAD = "| P | R | Acc | TP | FP | FN | TN |"


# ---------------------------------------------------------------------- baseline
def baseline_answers():
    """Most common gold-style answer per field among the TRAINING fact sentences."""
    from eval_generation import fact_prefixes
    by_field = defaultdict(Counter)
    for split, field, prefix, gold in fact_prefixes():
        if split == "train":
            by_field[field][gold] += 1
    return {f: c.most_common(1)[0] for f, c in by_field.items()}


# ---------------------------------------------------------------------- report
def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f, delimiter="\t")}


def settings_available(set_name):
    out = []
    for fn in sorted(os.listdir(RUNS)):
        m = re.match(rf"^eval2{'' if set_name == 'gold' else '_' + set_name}_rows_(sample|bestofk|beam)(?:_k(\d+))?\.tsv$", fn)
        if m:
            out.append((m.group(1), m.group(2) or "", os.path.join(RUNS, fn)))
    order = {"sample": 0, "bestofk": 1, "beam": 2}
    return sorted(out, key=lambda s: (order[s[0]], int(s[1] or 0)))


def label(gen, k):
    return {"sample": "gen1 sample", "bestofk": f"gen2 best-of-{k}", "beam": f"gen3 beam k={k}"}[gen]


def evaluate(gold, rows, thr):
    """Per question: (gold row, answer, outcome, best form)."""
    res = []
    for g in gold:
        ans, best = decide(rows[g["id"]], thr)
        res.append((g, ans, outcome(g, ans), best))
    return res


def breakdown(res, key):
    groups = defaultdict(list)
    for g, a, o, b in res:
        groups[key(g)].append(o)
    return {k: prf(v) for k, v in sorted(groups.items())}


def choose_threshold(tune_rows, tune):
    """Threshold of the sweep with the highest accuracy on the tuning set (ties: the
    higher threshold, i.e. the more cautious one)."""
    best = None
    for thr in THRESHOLDS:
        m = prf([o for _, _, o, _ in evaluate(tune, tune_rows, thr)])
        if best is None or m["A"] > best[1]["A"] + 1e-12:
            best = (thr, m)
    return best


def tf(t):
    return "none (-inf)" if t == -math.inf else f"{t:.2f}"


def report(args):
    gold = load_gold("gold")
    tune = load_gold("tune")
    settings = settings_available("gold")
    tune_settings = {(g, k): p for g, k, p in settings_available("tune")}
    if not settings:
        sys.exit("no runs/eval2_rows_*.tsv yet: run `eval_qa.py run` first")
    n_should = sum(g["answer_in_corpus"] == "yes" for g in gold)
    print(f"Gold set: {len(gold)} questions, {n_should} whose answer is in the corpus "
          f"({sum(g['entity_split'] == 'train' and g['answer_in_corpus'] == 'yes' for g in gold)} "
          f"training-split entities, "
          f"{sum(g['entity_split'] == 'heldout' and g['answer_in_corpus'] == 'yes' for g in gold)} "
          f"held-out), {len(gold) - n_should} that should be declined "
          f"({(len(gold) - n_should) / len(gold):.1%}). Tuning set: {len(tune)} other questions.")
    print(f"gold.csv sha256 {hashlib.sha256(open(GOLD['gold'], 'rb').read()).hexdigest()[:16]}")
    print("Matching: normalize_answer() (lowercase, NFC, tokenised like the corpus, punctuation "
          "and articles dropped, thousands separators removed, unit spellings unified), then "
          "exact equality of the token sequences.\n")

    # ---- thresholds chosen on the tuning set
    chosen = {}
    print("## 1. Confidence threshold chosen on the tuning set (accuracy, sweep values)\n")
    for gen, k, _ in settings:
        tp = tune_settings.get((gen, k))
        if tp:
            thr, m = choose_threshold(load_rows(tp), tune)
            chosen[(gen, k)] = thr
            print(f"  {label(gen, k)}: threshold {tf(thr)} (tuning accuracy {m['A']:.3f}, "
                  f"P {m['P']:.3f}, R {m['R']:.3f})")
        else:
            chosen[(gen, k)] = DEFAULT_THRESHOLD
            print(f"  {label(gen, k)}: no tuning run, Milestone 3 threshold {DEFAULT_THRESHOLD}")

    # ---- main table
    base = baseline_answers()
    base_res = []
    for g in gold:
        f = g["question_type"]
        ans = base[f][0] if f in base else None       # off-topic ("none") type: abstain
        base_res.append((g, ans, outcome(g, ans), None))
    all_res = {}
    print("\n## 2. Overall, at the threshold chosen on the tuning set\n")
    print("| System | Threshold " + HEAD + " Mean s / question |")
    print("| :- | -: " + "| -: " * 7 + "| -: |")
    print(f"| Baseline: most common answer per type | - | {fmt(prf([o for *_, o, _ in base_res]))} | 0 |")
    for gen, k, path in settings:
        rows = load_rows(path)
        thr = chosen[(gen, k)]
        res = evaluate(gold, rows, thr)
        all_res[(gen, k)] = (rows, res, thr)
        secs = sum(float(r["seconds"]) for r in rows.values()) / len(rows)
        print(f"| {label(gen, k)} | {tf(thr)} | {fmt(prf([o for *_, o, _ in res]))} | {secs:.1f} |")
    print("\nBaseline answers (most common training-fact answer per type): " +
          "; ".join(f"{f}: {a} ({n})" for f, (a, n) in sorted(base.items())))

    # main system = beam search (the chatbot's default generator)
    main_key = next((s for s in all_res if s[0] == "beam"), next(iter(all_res)))
    rows, res, thr = all_res[main_key]

    print("\n## 3. Threshold sweep (precision vs recall), every generator\n")
    print("| System | Threshold " + HEAD + " Answered |")
    print("| :- | -: " + "| -: " * 8 + "|")
    for (gen, k), (rws, _, _) in all_res.items():
        for t in THRESHOLDS:
            r2 = evaluate(gold, rws, t)
            m = prf([o for *_, o, _ in r2])
            print(f"| {label(gen, k)} | {tf(t)} | {fmt(m)} | {m['TP'] + m['FP']} |")

    for title, key in (("question type", lambda g: g["question_type"]),
                       ("entity split", lambda g: g["entity_split"])):
        print(f"\n## 4. By {title}, every system at its chosen threshold\n")
        systems = [("Baseline", base_res)] + [(label(*s), v[1]) for s, v in all_res.items()]
        groups = sorted({key(g) for g in gold})
        print(f"| {title} | n | " + " | ".join(f"{name} P / R / Acc" for name, _ in systems) + " |")
        print("| :- | -: |" + " :-: |" * len(systems))
        for grp in groups:
            cells = []
            for name, rr in systems:
                m = breakdown(rr, key)[grp]
                cells.append(f"{m['P']:.2f} / {m['R']:.2f} / {m['A']:.2f}")
            n = sum(1 for g in gold if key(g) == grp)
            print(f"| {grp} | {n} | " + " | ".join(cells) + " |")
    print("\n(n includes the questions that should be declined; P = 0 when nothing was answered.)")

    for (gen, k), (_, rr, t) in all_res.items():
        print(f"\nTP/FP/FN/TN by entity split, {label(gen, k)} (threshold {tf(t)}):")
        for grp, m in breakdown(rr, lambda g: g["entity_split"]).items():
            print(f"  {grp:8} {fmt(m)}")

    rule_table(gold, rows, res, thr, label(*main_key))
    error_analysis(gold, rows, res, thr, label(*main_key))
    for key2 in all_res:
        if key2 != main_key:
            rws, rr, t = all_res[key2]
            error_counts_only(gold, rws, rr, t, label(*key2))


# ---------------------------------------------------------------------- rule table
def rule_table(gold, rows, res, thr, name):
    print(f"\n## 5. Which rules do the work ({name}, threshold {tf(thr)})\n")
    print("Matched = questions on which the rule fired (first matching rule); answered = "
          "it gave an answer; correct = TP; precision = correct / answered.\n")
    stats = defaultdict(Counter)
    for g, a, o, b in res:
        r = rows[g["id"]]["rule"] or "(no rule matched)"
        stats[r]["matched"] += 1
        stats[r]["answered"] += a is not None
        stats[r]["correct"] += o == "TP"
        stats[r]["should"] += g["answer_in_corpus"] == "yes"
        stats[r]["right_field"] += rows[g["id"]]["field"] == g["question_type"]
    print("| Rule | Field | Matched | Of which answerable | Field = gold type | Answered | "
          "Correct | Precision |")
    print("| :- | :- | -: | -: | -: | -: | -: | -: |")
    names = [r.name for r in rules.RULES] + ["(no rule matched)"]
    fields = {r.name: r.field for r in rules.RULES}
    for n in sorted(names, key=lambda n: (-stats[n]["correct"], -stats[n]["matched"], names.index(n))):
        s = stats[n]
        p = f"{s['correct'] / s['answered']:.2f}" if s["answered"] else "-"
        print(f"| {n} | {fields.get(n, '-')} | {s['matched']} | {s['should']} | "
              f"{s['right_field']} | {s['answered']} | {s['correct']} | {p} |")
    never = [n for n in names[:-1] if not stats[n]["matched"]]
    print(f"\nRules that never fired ({len(never)} of {len(rules.RULES)}): {', '.join(never)}")
    tot = sum(s["correct"] for s in stats.values())
    top = sorted(stats.items(), key=lambda kv: -kv[1]["correct"])
    acc = 0
    for i, (n, s) in enumerate(top, 1):
        acc += s["correct"]
        if acc >= 0.8 * tot:
            print(f"The top {i} rules account for {acc} of {tot} correct answers (>= 80%).")
            break

    print("\nPhrasings vs rules (which phrasing landed on which rule):")
    by_phr = defaultdict(Counter)
    for g in gold:
        if g["answer_in_corpus"] == "yes":
            by_phr[(g["question_type"], g["phrasing"])][rows[g["id"]]["rule"] or "(none)"] += 1
    for (t, p), c in sorted(by_phr.items()):
        print(f"  {t:17} {p:48} -> " + ", ".join(f"{r} x{n}" for r, n in c.most_common()))

    print("\nPrefixes the best rules produce, next to the Milestone 1 fact sentence:")
    best_rules = [n for n, s in top[:5]]
    shown = Counter()
    for g, a, o, b in res:
        r = rows[g["id"]]["rule"]
        if r in best_rules and shown[r] < 3 and g["source_fact"]:
            prefs = json.loads(rows[g["id"]]["prefixes"])
            if not prefs:
                continue
            shown[r] += 1
            p = (b or {}).get("prefix") or prefs[0]["prefix"]
            c = (b or {}).get("cont") or prefs[0]["cont"]
            print(f"  [{r}] {g['question']}  ({o})\n      prefix:  {p} | {c}\n"
                  f"      M1 fact: {g['source_fact']}")


# ---------------------------------------------------------------------- error analysis
CATS = [
    ("no_rule", "no rule matched (or the rule that fired asks for another field)"),
    ("prefix_unseen", "a rule matched but the prefix never occurs in the training data"),
    ("generic", "the prefix occurs but the generator drifted into a generic continuation"),
    ("wrong_entity", "right kind of thing for the wrong entity"),
    ("extraction", "the continuation contained the right answer but extraction or normalisation lost it"),
    ("gold_ambiguous", "the gold answer itself was ambiguous"),
    ("below_threshold", "(extra) the right answer was found but its confidence was below the threshold"),
]


class TrainText:
    def __init__(self):
        with open(TRAIN_TEXT, encoding="utf-8") as f:
            self.text = "\n" + f.read()

    def has_prefix(self, prefix):
        """The prefix occurs in a training sentence (at its start or after a space)."""
        return ("\n" + prefix + " ") in self.text or (" " + prefix + " ") in self.text


def field_values():
    from eval_generation import fact_prefixes
    vals = defaultdict(set)
    for split, field, prefix, gold in fact_prefixes():
        vals[field].add(normalize_answer(gold))
    return vals


def categorize(g, row, ans, best, train, values):
    """One category for a wrong answer (FP) or a false abstention (FN)."""
    gold_n = normalize_answer(g["gold_answer"])
    prefs = json.loads(row["prefixes"])
    should = g["answer_in_corpus"] == "yes"
    if not row["rule"] or row["outcome"] in ("no_rule", "fallback", "no_model_call"):
        return "no_rule"
    if should and row["field"] != g["question_type"]:
        return "no_rule"
    if should:
        gtoks = g["gold_answer"].split()
        if (not type_ok(g["question_type"], gtoks)) or "," in gtoks or gtoks[0] in NOT_A_NAME:
            return "gold_ambiguous"
    if row["outcome"] == "oov_entity" or not prefs or not any(train.has_prefix(p["prefix"]) for p in prefs):
        return "prefix_unseen"
    if should:
        # was the gold answer anywhere in what the generator produced?
        for p in prefs:
            for c in p["all_conts"]:
                toks = c.split()
                n = len(gtoks)
                if any(normalize_answer(" ".join(toks[i:i + n])) == gold_n
                       for i in range(len(toks) - n + 1)):
                    if best and normalize_answer(best["answer"]) == gold_n:
                        return "below_threshold"
                    return "extraction"
    cand = ans if ans is not None else (best or {}).get("answer")
    if cand and normalize_answer(cand) in values.get(row["field"], ()):
        return "wrong_entity"
    return "generic"


def error_analysis(gold, rows, res, thr, name):
    train = TrainText()
    values = field_values()
    print(f"\n## 6. Error analysis: every wrong answer (FP) and false abstention (FN), "
          f"{name}, threshold {tf(thr)}\n")
    cats = defaultdict(list)
    for g, a, o, b in res:
        if o in ("FP", "FN"):
            cats[categorize(g, rows[g["id"]], a, b, train, values)].append((g, a, o, b))
    print("| Category | FP | FN | Total |\n| :- | -: | -: | -: |")
    for key, desc in CATS:
        items = cats[key]
        fp = sum(o == "FP" for *_, o, _ in items)
        print(f"| {desc} | {fp} | {len(items) - fp} | {len(items)} |")
    print(f"| total | {sum(o == 'FP' for v in cats.values() for *_, o, _ in v)} | "
          f"{sum(o == 'FN' for v in cats.values() for *_, o, _ in v)} | "
          f"{sum(len(v) for v in cats.values())} |")
    print("\nExamples (up to 4 per category; the first is the one quoted in the report):")
    for key, desc in CATS:
        if not cats[key]:
            continue
        print(f"\n  {desc}:")
        for g, a, o, b in cats[key][:4]:
            r = rows[g["id"]]
            prefs = json.loads(r["prefixes"])
            p = (b or {}).get("prefix") or (prefs[0]["prefix"] if prefs else "-")
            c = (b or {}).get("cont") or (prefs[0]["cont"] if prefs else "-")
            sc = f"{b['score']:.2f}" if b else "-"
            print(f"    {o} {g['id']} [{g['entity_split']}] {g['question']}  gold: {g['gold_answer'] or '(decline)'}"
                  f"\n        rule {r['rule'] or '-'} -> field {r['field'] or '-'}, outcome {r['outcome']}; "
                  f"prefix: {p} | {c}  -> answer: {a or '(abstain)'}  conf {sc}")


def error_counts_only(gold, rows, res, thr, name):
    train = TrainText()
    values = field_values()
    c = Counter()
    for g, a, o, b in res:
        if o in ("FP", "FN"):
            c[categorize(g, rows[g["id"]], a, b, train, values)] += 1
    print(f"\nError categories, {name} (threshold {tf(thr)}): " +
          ", ".join(f"{k} {c[k]}" for k, _ in CATS))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--gen", type=gen_choice, default="beam")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--seed", type=int, default=461)
    r.add_argument("--set", choices=["gold", "tune"], default="gold")
    sub.add_parser("report")
    args = ap.parse_args()
    (run if args.cmd == "run" else report)(args)


if __name__ == "__main__":
    main()
