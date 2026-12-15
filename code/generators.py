"""The three generators of Milestone 3, plus the order-n MLE models used to compare them.

    gen1  sample_binning   sampling by binning: the vocabulary is laid out on [0, 1) with one
                           bin per token, as wide as its interpolated probability; a uniform
                           draw picks the bin (our own cumulative sum + binary search).
    gen2  best_of_k        k independent gen1 continuations, keep the lowest perplexity.
    gen3  beam_search      keep the k best partial continuations, extend each by every token,
                           keep the best k, until every beam has ended or the length limit.

Every generator conditions on the padded prefix (4 x <s> + prefix) and returns a
Continuation: the generated words (without </s>), the natural-log probability of every
generated token (the final </s> included when the continuation finished), and whether
</s> was produced. Perplexity is computed over exactly those scored tokens, so a
continuation that stops at the length limit is not compared on a different footing.

<s> has probability zero and is never generated. <unk> is a real token of the model
(probability mass of all rare words), but it is useless as output, so it gets no bin and
is never a beam extension; the binning draw is then uniform on [0, total mass) instead of
[0, 1), which is the same as renormalising the remaining bins. Scores always use the
model's unrenormalised log probabilities.
"""

import bisect
import math
import random
from collections import namedtuple
from itertools import accumulate

from ngram_lm import BOS_ID, EOS_ID, UNK_ID

GENERATORS = ("sample", "bestofk", "beam")
ALIASES = {"1": "sample", "gen1": "sample", "2": "bestofk", "gen2": "bestofk",
           "3": "beam", "gen3": "beam"}


class Continuation(namedtuple("Continuation", "words logprobs finished")):
    @property
    def logprob(self):
        return sum(self.logprobs)

    @property
    def n_scored(self):
        return len(self.logprobs)

    @property
    def perplexity(self):
        if not self.logprobs:
            return math.inf
        return math.exp(-self.logprob / len(self.logprobs))

    def text(self):
        return " ".join(self.words) + (" </s>" if self.finished else " ...")


# ---------------------------------------------------------------------- models
class OrderNModel:
    """A single maximum-likelihood order (no interpolation), with the same interface as
    model.InterpolatedLM: used to sample whole sentences from the unigram and bigram
    (and un-interpolated 5-gram) estimates. If the order-n context was never seen
    (impossible when the model generates from <s> itself) it backs off to order n-1."""

    def __init__(self, lm, n):
        self.lm, self.n = lm, n

    def _order(self, hist):
        n = self.n
        while n > 1 and self.lm.context_count(n, hist) == 0:
            n -= 1
        return n

    def fast_distribution(self, hist):
        n = self._order(hist)
        if n == 1:
            c1, N = self.lm.counts[1], self.lm.N
            return {w: c1.get(w, 0) / N for w in self.lm.predict_ids()}
        c = self.lm.context_count(n, hist)
        return {w: self.lm.ngram_count(n, hist, w) / c for w in self.lm.followers(n, hist)}

    def prob(self, hist, w):
        return self.lm.mle(self._order(hist), hist, w) or 0.0

    def logprob(self, hist, w):
        p = self.prob(hist, w)
        return math.log(p) if p > 0 else -math.inf

    def top_k(self, hist, k, banned=()):
        dist = self.fast_distribution(hist)
        best = sorted(((p, w) for w, p in dist.items() if w not in banned and p > 0),
                      reverse=True)[:k]
        return [(math.log(p), w) for p, w in best]

    def default_banned(self):
        return {BOS_ID, UNK_ID} if self.lm.has_unk else {BOS_ID}


# ---------------------------------------------------------------------- gen1
def cumulative_bins(dist, banned):
    """Lay the tokens out on a line: ids[j] owns [edges[j-1], edges[j]) (edges[-1] is the
    total mass). Tokens are laid out in id order (most frequent first), so the layout is
    the same on every run and the draw depends only on the seed."""
    # Milestone 4: the same running sum (left to right, starting at the first kept p) as
    # the Milestone 3 loop, computed by itertools.accumulate, so the edges are identical.
    ids = [w for w, p in dist.items() if p > 0.0 and w not in banned]
    edges = list(accumulate(dist[w] for w in ids))
    return ids, edges


def find_bin(edges, u):
    """Index of the first bin whose right edge is > u (binary search; u < edges[-1])."""
    lo, hi = 0, len(edges) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] > u:
            hi = mid
        else:
            lo = mid + 1
    return lo


def unigram_line(model, banned):
    """Cumulative unigram COUNTS over the non-banned ids in id order (integers, exact),
    computed once per model and reused by every draw of the two-level sampler."""
    key = ("_unigram_line", frozenset(banned))
    cache = model.__dict__.setdefault("_m4_cache", {})
    if key not in cache:
        c1 = model.lm.counts[1]
        ids = [w for w in model.lm.predict_ids() if w not in banned and c1.get(w, 0) > 0]
        cache[key] = (ids, list(accumulate(c1[w] for w in ids)))
    return cache[key]


def two_level_bins(model, hist, banned):
    """The binning layout of the Milestone 4 gen1. The line [0, total) is cut into
      part A: one bin per candidate w (a word seen after the context), as wide as
              sum_{n>=2} l_n P_n(w | context);
      part B: one bin per word, as wide as l1 * P1(w) (the unigram share, the same for
              every context up to the factor l1, so its cumulative sums are precomputed).
    A word's two bins together are exactly as wide as its probability P(w | hist), so a
    uniform draw picks w with that probability: the same distribution as the Milestone 3
    layout (one bin per word), only the position of the bins on the line differs.
    Returns (candidate ids, their cumulative edges, l1 / N, unigram ids, unigram cumulative
    counts)."""
    lam, exc = model.candidate_probs(hist, excess=True)
    cids = [w for w, p in exc.items() if p > 0.0 and w not in banned]
    cedges = list(accumulate(exc[w] for w in cids))
    uids, ucum = unigram_line(model, banned)
    return cids, cedges, lam[0] / model.lm.N, uids, ucum


def sample_binning(model, prefix_ids, rng, max_len=30):
    """gen1: one continuation by repeated binning draws. For the interpolated model the
    two-level layout of two_level_bins() is used (Milestone 4 speed-up: about 10x faster,
    same distribution; the Milestone 3 one-bin-per-word layout, sample_binning_m3, gives
    different draws for the same seed). Other models use the one-bin-per-word layout."""
    if not hasattr(model, "candidate_probs"):
        return sample_binning_m3(model, prefix_ids, rng, max_len)
    banned = model.default_banned()
    out, lps = [], []
    for _ in range(max_len):
        hist = model.lm.history(prefix_ids + out)
        cids, cedges, scale, uids, ucum = two_level_bins(model, hist, banned)
        mass_a = cedges[-1] if cedges else 0.0
        u = rng.random() * (mass_a + scale * ucum[-1])
        if u < mass_a:
            w = cids[min(bisect.bisect_right(cedges, u), len(cids) - 1)]
        else:
            v = (u - mass_a) / scale
            w = uids[min(bisect.bisect_right(ucum, v), len(uids) - 1)]
        lps.append(model.logprob(hist, w))
        if w == EOS_ID:
            return Continuation(_words(model, out), lps, True)
        out.append(w)
    return Continuation(_words(model, out), lps, False)


def sample_binning_m3(model, prefix_ids, rng, max_len=30):
    """gen1 as in Milestone 3: one bin per word over the whole vocabulary."""
    banned = model.default_banned()
    out, lps = [], []
    for _ in range(max_len):
        dist = model.fast_distribution(model.lm.history(prefix_ids + out))
        ids, edges = cumulative_bins(dist, banned)
        w = ids[find_bin(edges, rng.random() * edges[-1])]
        lps.append(math.log(dist[w]))
        if w == EOS_ID:
            return Continuation(_words(model, out), lps, True)
        out.append(w)
    return Continuation(_words(model, out), lps, False)


# ---------------------------------------------------------------------- gen2
def best_of_k(model, prefix_ids, rng, k=10, max_len=30, return_all=False):
    """gen2: k independent gen1 draws (one shared rng, so they differ), lowest perplexity
    wins; ties go to the earlier draw."""
    draws = [sample_binning(model, prefix_ids, rng, max_len) for _ in range(k)]
    best = min(draws, key=lambda c: c.perplexity)
    return (best, draws) if return_all else best


# ---------------------------------------------------------------------- gen3
def beam_score(logprob, n_tokens, mode):
    """'sum': total log probability. 'mean': average log probability per token, i.e.
    -log(perplexity), which removes the bias towards short continuations."""
    if mode == "sum":
        return logprob
    return logprob / max(1, n_tokens)


def beam_search(model, prefix_ids, k=5, max_len=30, score="sum", return_all=False):
    """gen3: a beam of width k. Every live beam is extended by every token; only the k
    best extensions of each beam can be among the k best overall (they share the beam's
    score), so model.top_k(hist, k) gives the same result as trying the whole vocabulary.
    A beam that produced </s> is finished: it is carried into the next round unchanged
    and keeps competing for one of the k places. Stops when all k beams are finished or
    max_len tokens have been generated."""
    banned = model.default_banned()
    beams = [([], [], False)]                    # (ids, per-token logprobs, finished)
    for _ in range(max_len):
        if all(done for _, _, done in beams):
            break
        pool = []
        for seq, lps, done in beams:
            if done:
                pool.append((seq, lps, done))
                continue
            for lp, w in model.top_k(model.lm.history(prefix_ids + seq), k, banned):
                if w == EOS_ID:
                    pool.append((seq, lps + [lp], True))
                else:
                    pool.append((seq + [w], lps + [lp], False))
        pool.sort(key=lambda b: -beam_score(sum(b[1]), len(b[1]), score))
        beams = pool[:k]
    # A beam cut off by max_len is incomplete: only fall back to one if none finished.
    ranked = sorted(beams, key=lambda b: (not b[2], -beam_score(sum(b[1]), len(b[1]), score)))
    conts = [Continuation(_words(model, seq), lps, done) for seq, lps, done in ranked]
    return (conts[0], conts) if return_all else conts[0]


# ---------------------------------------------------------------------- dispatch
def generate(model, prefix_tokens, gen="beam", k=5, rng=None, seed=461, max_len=30,
             score="sum", return_all=False):
    """One entry point for all three generators (used by generate.py and chatbot.py).
    k is the number of samples for gen2 and the beam width for gen3 (unused by gen1).
    return_all=True returns every candidate the generator looked at, best first: the
    final k beams (gen3), the k draws sorted by perplexity (gen2), the one draw (gen1)."""
    gen = ALIASES.get(gen, gen)
    prefix_ids = model.lm.encode(prefix_tokens)
    if gen == "beam":
        best, beams = beam_search(model, prefix_ids, k=k, max_len=max_len, score=score,
                                  return_all=True)
        return beams if return_all else best
    rng = rng or random.Random(seed)
    if gen == "bestofk":
        best, draws = best_of_k(model, prefix_ids, rng, k=k, max_len=max_len, return_all=True)
        return sorted(draws, key=lambda c: c.perplexity) if return_all else best
    if gen == "sample":
        c = sample_binning(model, prefix_ids, rng, max_len=max_len)
        return [c] if return_all else c
    raise ValueError(f"unknown generator {gen!r}; choose from {GENERATORS}")


def token_logprobs(model, prefix_tokens, tokens):
    """ln P of each token of `tokens` after the prefix (used to score a given answer)."""
    ids = model.lm.encode(prefix_tokens)
    out = []
    for w in model.lm.encode(tokens):
        out.append(model.logprob(model.lm.history(ids), w))
        ids.append(w)
    return out


def _words(model, ids):
    return [model.lm.vocab[i] for i in ids]
