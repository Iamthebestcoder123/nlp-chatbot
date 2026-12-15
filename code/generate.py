"""Generate continuations with any of the three generators, selected by a flag.

    python code/generate.py --gen 1 the capital of canada is               # gen1: binning sample
    python code/generate.py --gen 2 --k 10 the capital of canada is        # gen2: best of 10 samples
    python code/generate.py --gen 3 --k 5 the capital of canada is         # gen3: beam width 5
    python code/generate.py --gen 3 --k 5 --beam-score mean ...            # beam ranked by -log PPL
    python code/generate.py --gen 1 --n 5 the population of                # 5 samples (one seeded rng)
    python code/generate.py --gen 1 --order 2 --n 5                        # 5 whole sentences, bigram MLE

k is the number of samples for gen2 and the beam width for gen3 (gen1 ignores it).
With no prefix the generator starts from <s> and produces a whole sentence. --order 1, 2
or 5 uses that single maximum-likelihood order instead of the interpolated model.

A prefix must be tokenized like the corpus: lowercase, punctuation split off by spaces.
The prefix given here is lowercased and tokenized with text.tokenize; words that are not
in the vocabulary are reported and become <unk>.
"""

import argparse
import json
import os
import random
import time

from generators import ALIASES, GENERATORS, OrderNModel, generate
from interpolation import weights_from_json
from model import InterpolatedLM
from ngram_lm import NGramLM
from text import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "data", "model", "ngram5.lm.xz")
WEIGHTS = os.path.join(ROOT, "data", "model", "weights.json")


def load(scheme="bucketed", path=MODEL):
    """The saved Milestone 2 model: 5-gram counts + the tuned interpolation weights."""
    lm = NGramLM.load(path)
    with open(WEIGHTS, encoding="utf-8") as f:
        weights = weights_from_json(json.load(f)[scheme])
    return InterpolatedLM(lm, weights)


def gen_choice(s):
    s = ALIASES.get(s, s)
    if s not in GENERATORS:
        raise argparse.ArgumentTypeError(f"choose 1/2/3 or one of {GENERATORS}")
    return s


def describe(cont):
    return (f"{cont.text()}   (ln P = {cont.logprob:.2f}, {cont.n_scored} tokens, "
            f"PPL = {cont.perplexity:.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", nargs="*", help="prefix words (none: a whole sentence)")
    ap.add_argument("--gen", type=gen_choice, default="beam",
                    help="1|sample (binning), 2|bestofk, 3|beam (default beam)")
    ap.add_argument("--k", type=int, default=5,
                    help="gen2: number of samples; gen3: beam width (default 5)")
    ap.add_argument("--beam-score", choices=["sum", "mean"], default="sum",
                    help="gen3 ranking: total log prob (sum) or per-token mean (-log PPL)")
    ap.add_argument("--n", type=int, default=1, help="how many continuations to print")
    ap.add_argument("--seed", type=int, default=461, help="random seed (gen1/gen2)")
    ap.add_argument("--max-len", type=int, default=30, help="max generated tokens")
    ap.add_argument("--order", choices=["1", "2", "5", "interp"], default="interp",
                    help="single MLE order instead of the interpolated model")
    args = ap.parse_args()

    t0 = time.time()
    model = load()
    if args.order != "interp":
        model = OrderNModel(model.lm, int(args.order))
    prefix = tokenize(" ".join(args.prefix))
    oov = [w for w in prefix if w not in model.lm.word2id]
    print(f"model loaded in {time.time() - t0:.1f}s; generator {args.gen}, k={args.k}, "
          f"order {args.order}, seed {args.seed}, max length {args.max_len}"
          + (f", beam score {args.beam_score}" if args.gen == "beam" else ""))
    print(f"PREFIX: {' '.join(prefix) or '<s>'}"
          + (f"   (out of vocabulary -> <unk>: {', '.join(oov)})" if oov else ""))
    rng = random.Random(args.seed)
    for _ in range(args.n):
        cont = generate(model, prefix, args.gen, k=args.k, rng=rng, max_len=args.max_len,
                        score=args.beam_score)
        print("  " + describe(cont))


if __name__ == "__main__":
    main()
