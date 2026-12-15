"""Milestone 4 speed-ups. fast_distribution, cumulative_bins and top_k (beam search) must
give exactly (bit for bit) the values of the Milestone 3 versions; the two-level binning
layout of gen1 must give every word exactly its probability. No saved model needed."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))

from generators import sample_binning, two_level_bins
from interpolation import BucketedWeights, FixedWeights
from model import InterpolatedLM
from ngram_lm import NGramLM

CORPUS = [
    "the capital of canada is ottawa .",
    "the capital of kenya is nairobi .",
    "the capital of peru is lima .",
    "ottawa is the capital of canada .",
    "the population of kenya is 5 .",
    "the capital of canada is a city .",
    "the city of ottawa is the capital .",
    "kenya is a country .",
]


def m3_fast_distribution(m, hist):
    """The Milestone 3 implementation, verbatim."""
    l1 = m.weights_for(hist)[0]
    c1, N = m.lm.counts[1], m.lm.N
    dist = {w: l1 * c1.get(w, 0) / N for w in m.lm.predict_ids()}
    for w in m.candidates(hist):
        dist[w] = m.prob(hist, w)
    return dist


def m3_top_k(m, hist, k, banned=()):
    """The Milestone 3 InterpolatedLM.top_k, verbatim (prob() per candidate)."""
    import heapq
    import math
    cand = m.candidates(hist)
    cand.difference_update(banned)
    scored = [(m.prob(hist, w), w) for w in cand]
    added = 0
    for w in m._ranked_unigrams():
        if added == k:
            break
        if w in cand or w in banned:
            continue
        scored.append((m.prob(hist, w), w))
        added += 1
    best = heapq.nlargest(k, scored)
    return [(math.log(p), w) for p, w in best if p > 0]


def m3_cumulative_bins(dist, banned):
    ids, edges = [], []
    total = 0.0
    for w, p in dist.items():
        if p <= 0.0 or w in banned:
            continue
        total += p
        ids.append(w)
        edges.append(total)
    return ids, edges


def models():
    lm = NGramLM.train([s.split() for s in CORPUS], min_count=1)
    fixed = FixedWeights([0.1, 0.15, 0.2, 0.25, 0.3])
    table = {(k, b): [1.0 / k] * k for k in range(1, 6) for b in range(7)}
    table[(5, 0)] = [0.13, 0.37, 0.21, 0.15, 0.14]
    return [InterpolatedLM(lm, fixed), InterpolatedLM(lm, BucketedWeights(table, fixed))]


class TestFastDistribution(unittest.TestCase):
    def histories(self, m):
        out = []
        for s in CORPUS:
            ids = m.lm.encode(s.split())
            for i in range(len(ids) + 1):
                out.append(m.lm.history(ids[:i]))
        return out

    def test_identical_to_milestone3(self):
        for m in models():
            for hist in self.histories(m):
                new, old = m.fast_distribution(hist), m3_fast_distribution(m, hist)
                self.assertEqual(list(new), list(old))          # same keys, same order
                for w in old:
                    self.assertEqual(new[w], old[w], (hist, w))  # exact float equality

    def test_bins_identical(self):
        from generators import cumulative_bins
        for m in models():
            for hist in self.histories(m):
                d = m.fast_distribution(hist)
                self.assertEqual(cumulative_bins(d, m.default_banned()),
                                 m3_cumulative_bins(d, m.default_banned()))

    def test_top_k_identical_to_milestone3(self):
        for m in models():
            for hist in self.histories(m):
                for k in (1, 3, 5, 50):
                    self.assertEqual(m.top_k(hist, k, m.default_banned()),
                                     m3_top_k(m, hist, k, m.default_banned()))

    def test_two_level_bins_give_each_word_its_probability(self):
        for m in models():
            banned = m.default_banned()
            for hist in self.histories(m):
                cids, cedges, scale, uids, ucum = two_level_bins(m, hist, banned)
                width = {}
                for j, w in enumerate(cids):
                    width[w] = width.get(w, 0.0) + cedges[j] - (cedges[j - 1] if j else 0.0)
                for j, w in enumerate(uids):
                    width[w] = width.get(w, 0.0) + scale * (ucum[j] - (ucum[j - 1] if j else 0))
                for w in m.lm.predict_ids():
                    if w in banned:
                        self.assertNotIn(w, width)
                    else:
                        self.assertAlmostEqual(width.get(w, 0.0), m.prob(hist, w), places=12)

    def test_seeded_samples_reproducible(self):
        m = models()[1]
        prefix = m.lm.encode("the capital of".split())
        a = [sample_binning(m, prefix, random.Random(s), 8).words for s in range(20)]
        self.assertEqual(a, [sample_binning(m, prefix, random.Random(s), 8).words for s in range(20)])


if __name__ == "__main__":
    unittest.main()
