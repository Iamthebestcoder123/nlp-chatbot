"""The interpolated language model: NGramLM counts + a weight scheme."""

import heapq
import math

from interpolation import interpolate
from ngram_lm import BOS_ID, EOS_ID, ORDER, UNK_ID


class InterpolatedLM:
    def __init__(self, lm, weights):
        self.lm = lm
        self.weights = weights
        self._unigram_rank = None

    # ------------------------------------------------------------------ scoring
    def weights_for(self, hist):
        _, k, c = self.lm.order_stats(hist, EOS_ID)
        return self.weights.get(k, c)

    def prob(self, hist, w):
        probs, k, c = self.lm.order_stats(hist, w)
        return interpolate(probs, self.weights.get(k, c))

    def logprob(self, hist, w):
        p = self.prob(hist, w)
        return math.log(p) if p > 0 else -math.inf

    def sentence_logprob(self, tokens):
        """Natural-log probability of a whole sentence including its </s>."""
        ids = self.lm.encode(tokens) + [EOS_ID]
        hist = [BOS_ID] * (ORDER - 1)
        total = 0.0
        for w in ids:
            total += self.logprob(hist, w)
            hist = hist[1:] + [w]
        return total

    def distribution(self, hist):
        """P(w | hist) for every id in the prediction vocabulary (</s> included)."""
        return {w: self.prob(hist, w) for w in self.lm.predict_ids()}

    def fast_distribution(self, hist):
        """Same values as distribution(): a non-candidate id only gets lambda_1 * P_1.

        Milestone 4 speed-up (same floats, bit for bit, as the Milestone 3 version, which
        called prob() for every candidate): a candidate's probability is built order by
        order in the same sequence of float operations interpolate() uses,
        0 + l1*P1 + l2*P2 + ... (an order a word does not follow adds l*0.0 = 0.0, which
        changes nothing), but each order's context is looked up once instead of once per
        word. Checked against prob() in tests/test_fast_distribution.py."""
        lam, acc = self.candidate_probs(hist)
        l1 = lam[0]
        c1, N = self.lm.counts[1], self.lm.N
        dist = {w: l1 * c1.get(w, 0) / N for w in self.lm.predict_ids()}
        dist.update(acc)
        return dist

    def candidate_probs(self, hist, excess=False):
        """(weights, {candidate id: P(w | hist)}), the probabilities bit-identical to
        prob(). With excess=True the values leave out the unigram term l1*P1(w), i.e.
        they are sum over n >= 2 of l_n * P_n(w) (used by the two-level binning sampler)."""
        lam = self.weights_for(hist)
        l1 = lam[0]
        c1, N = self.lm.counts[1], self.lm.N
        acc = {}
        for n in range(2, len(lam) + 1):
            c_ctx = self.lm.context_count(n, hist)
            if c_ctx == 0:
                break
            ln, cn = lam[n - 1], self.lm.counts[n]
            pairs = self.lm.follower_keys(n, hist)
            if n == 2:
                if excess:
                    acc = {w: ln * (cn[key] / c_ctx) for w, key in pairs}
                else:
                    acc = {w: l1 * (c1.get(w, 0) / N) + ln * (cn[key] / c_ctx) for w, key in pairs}
            else:
                for w, key in pairs:
                    acc[w] += ln * (cn[key] / c_ctx)
        return lam, acc

    # ------------------------------------------------------------------ top-k
    def _ranked_unigrams(self):
        if self._unigram_rank is None:
            c1 = self.lm.counts[1]
            self._unigram_rank = sorted(c1, key=lambda w: -c1[w])
        return self._unigram_rank

    def candidates(self, hist):
        """Every id with nonzero probability from an order >= 2 (one of whose seen
        contexts it follows). Any other id gets only lambda_1 * P_1(w)."""
        cand = set()
        for n in range(2, ORDER + 1):
            if self.lm.context_count(n, hist) == 0:
                break
            cand.update(self.lm.followers(n, hist))
        return cand

    def top_k(self, hist, k, banned=()):
        """The k most probable next ids with their natural-log probabilities, exactly:
        the best ids are either candidates or, for the rest, the most frequent unigrams."""
        # Milestone 4: candidate probabilities from candidate_probs() (bit-identical to
        # prob(), one context lookup per order instead of per word); a non-candidate's
        # prob() is 0 + l1*(c1/N) + l2*0.0 + ... = l1*(c1/N), computed directly.
        lam, cand = self.candidate_probs(hist)
        for b in banned:
            cand.pop(b, None)
        scored = [(p, w) for w, p in cand.items()]
        l1, c1, N = lam[0], self.lm.counts[1], self.lm.N
        added = 0
        for w in self._ranked_unigrams():
            if added == k:
                break
            if w in cand or w in banned:
                continue
            scored.append((l1 * (c1.get(w, 0) / N), w))
            added += 1
        best = heapq.nlargest(k, scored)
        return [(math.log(p), w) for p, w in best if p > 0]

    def default_banned(self):
        """<s> is never predicted; <unk> is a real model token but useless as output."""
        return {BOS_ID, UNK_ID} if self.lm.has_unk else {BOS_ID}
