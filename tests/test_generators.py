"""The three generators on a tiny hand-made corpus (no saved model needed, < 1 s)."""

import itertools
import math
import os
import random
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))

from generators import (Continuation, OrderNModel, beam_search, best_of_k, cumulative_bins,
                        find_bin, generate, sample_binning)
from interpolation import FixedWeights
from model import InterpolatedLM
from ngram_lm import EOS_ID, NGramLM

CORPUS = [
    "the capital of canada is ottawa .",
    "the capital of kenya is nairobi .",
    "the capital of peru is lima .",
    "ottawa is the capital of canada .",
    "the population of kenya is 5 .",
    "the capital of canada is a city .",
]


def toy_model():
    lm = NGramLM.train([s.split() for s in CORPUS], min_count=1)
    return InterpolatedLM(lm, FixedWeights([0.1, 0.15, 0.2, 0.25, 0.3]))


class TestBinning(unittest.TestCase):
    def test_find_bin_edges(self):
        edges = [0.1, 0.3, 1.0]                     # bins [0,.1) [.1,.3) [.3,1)
        for u, j in [(0.0, 0), (0.05, 0), (0.1, 1), (0.2999, 1), (0.3, 2), (0.999, 2)]:
            self.assertEqual(find_bin(edges, u), j, u)

    def test_bins_skip_banned_and_zero(self):
        ids, edges = cumulative_bins({1: 0.5, 2: 0.0, 3: 0.25, 4: 0.25}, banned={4})
        self.assertEqual(ids, [1, 3])
        self.assertAlmostEqual(edges[-1], 0.75)

    def test_sampling_matches_distribution(self):
        """The first token after "the capital of" is drawn with the model's probabilities
        (renormalised over the non-banned tokens)."""
        m = toy_model()
        prefix = m.lm.encode("the capital of".split())
        dist = m.fast_distribution(m.lm.history(prefix))
        banned = m.default_banned()
        total = sum(p for w, p in dist.items() if w not in banned)
        rng = random.Random(1)
        n = 20000
        counts = Counter()
        for _ in range(n):
            c = sample_binning(m, prefix, rng, max_len=1)
            counts[c.words[0] if c.words else "</s>"] += 1
        for w, p in dist.items():
            if w in banned or p == 0:
                continue
            word = m.lm.vocab[w]
            expected = p / total
            self.assertAlmostEqual(counts[word] / n, expected, delta=0.015, msg=word)

    def test_seeded_runs_are_reproducible(self):
        m = toy_model()
        a = generate(m, ["the"], "sample", seed=7)
        b = generate(m, ["the"], "sample", seed=7)
        self.assertEqual(a, b)

    def test_logprobs_are_the_models(self):
        m = toy_model()
        c = generate(m, "the capital of".split(), "sample", seed=3)
        ids = m.lm.encode("the capital of".split())
        gen = m.lm.encode(c.words) + ([EOS_ID] if c.finished else [])
        for w, lp in zip(gen, c.logprobs):
            self.assertAlmostEqual(lp, m.logprob(m.lm.history(ids), w))
            ids.append(w)


class TestBestOfK(unittest.TestCase):
    def test_lowest_perplexity_wins(self):
        m = toy_model()
        best, draws = best_of_k(m, m.lm.encode(["the"]), random.Random(5), k=8,
                                return_all=True)
        self.assertEqual(len(draws), 8)
        self.assertEqual(best.perplexity, min(d.perplexity for d in draws))

    def test_perplexity(self):
        c = Continuation(["a", "b"], [math.log(0.5), math.log(0.25), math.log(0.5)], True)
        self.assertAlmostEqual(c.perplexity, (0.5 * 0.25 * 0.5) ** (-1 / 3))


class TestBeam(unittest.TestCase):
    def exhaustive_best(self, m, prefix, max_len):
        """Best finished continuation of at most max_len words by total log prob."""
        vocab = [w for w in m.lm.predict_ids() if w not in m.default_banned() and w != EOS_ID]
        best = (-math.inf, None)
        for n in range(max_len):
            for seq in itertools.product(vocab, repeat=n):
                ids = m.lm.encode(prefix)
                lp = 0.0
                for w in list(seq) + [EOS_ID]:
                    lp += m.logprob(m.lm.history(ids), w)
                    ids.append(w)
                best = max(best, (lp, [m.lm.vocab[w] for w in seq]))
        return best

    def test_wide_beam_is_exact(self):
        """With a beam wider than every set of partial continuations, beam search finds
        the most probable continuation (checked by enumerating them all)."""
        m = toy_model()
        for prefix in ["the capital of canada is", "the population of", "ottawa"]:
            p = prefix.split()
            lp, words = self.exhaustive_best(m, p, max_len=3)
            c = beam_search(m, m.lm.encode(p), k=400, max_len=3)
            self.assertTrue(c.finished)
            self.assertEqual(c.words, words, prefix)
            self.assertAlmostEqual(c.logprob, lp)

    def test_beam_finds_the_fact(self):
        m = toy_model()
        c = generate(m, "the capital of kenya is".split(), "beam", k=3)
        self.assertEqual(c.words, ["nairobi", "."])

    def test_width_one_is_greedy(self):
        m = toy_model()
        p = m.lm.encode("the capital of".split())
        c = beam_search(m, p, k=1, max_len=10)
        ids, words = list(p), []
        for _ in range(10):
            lp, w = m.top_k(m.lm.history(ids), 1, m.default_banned())[0]
            if w == EOS_ID:
                break
            words.append(m.lm.vocab[w])
            ids.append(w)
        self.assertEqual(c.words, words)

    def test_mean_score_prefers_longer(self):
        """Total log prob can only fall as a beam grows, so 'sum' never prefers a longer
        continuation for being longer; 'mean' (= -log PPL) can."""
        m = toy_model()
        p = m.lm.encode("the capital of canada is".split())
        s = beam_search(m, p, k=4, max_len=6, score="sum")
        a = beam_search(m, p, k=4, max_len=6, score="mean")
        self.assertGreaterEqual(s.logprob, a.logprob - 1e-12)
        self.assertLessEqual(a.perplexity, s.perplexity + 1e-12)


class TestOrderN(unittest.TestCase):
    def test_bigram_distribution_sums_to_one(self):
        m = toy_model()
        for n in (1, 2, 5):
            om = OrderNModel(m.lm, n)
            hist = m.lm.history(m.lm.encode("the capital of".split()))
            self.assertAlmostEqual(sum(om.fast_distribution(hist).values()), 1.0)


if __name__ == "__main__":
    unittest.main()
