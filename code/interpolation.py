"""Interpolation weights and how they are tuned (deleted interpolation / EM on dev).

Every scheme computes  P(w | h) = sum_n lambda_n(h) * P_n(w | h)  where the P_n are the
maximum-likelihood estimates of NGramLM.order_stats. Nothing is ever added to a count:
there is no add-one / add-k smoothing anywhere.

Schemes
  FixedWeights    one weight vector for every context; an order whose context was never
                  seen contributes 0 (the toy-corpus convention). The distribution then
                  sums to sum of the lambdas of the seen orders, i.e. < 1 when the 5-gram
                  context is unseen. Used for the toy test and as the "global" baseline.
  BucketedWeights context-dependent weights. A context's bucket is (k, b): k is the highest
                  order whose context was seen in training and b a log2 bin of that
                  context's count. Each bucket has its own weights over orders 1..k that
                  sum to one, so every distribution sums to exactly one, whatever the
                  context. This is the final model.

Tuning (deleted interpolation, Jelinek & Mercer 1980; J&M 3rd ed. section 3.6):
  treat the orders as components of a mixture and maximise the dev log-likelihood with EM.
    E-step  r_tn = lambda_n P_n(w_t|h_t) / sum_m lambda_m P_m(w_t|h_t)
    M-step  lambda_n = (1/T) sum_t r_tn                      (T tokens in the bucket)
  Each iteration cannot lower the dev log-likelihood; we stop when it changes by < tol.
"""

import math

from ngram_lm import ORDER


def count_bin(c):
    """log2 bin of a context count: 1 -> 0, 2-3 -> 1, 4-7 -> 2, ..., >= 64 -> 6."""
    return min(c.bit_length() - 1, 6)


class FixedWeights:
    name = "global"

    def __init__(self, lambdas):
        """lambdas[n-1] is the weight of order n (lambda_1 first)."""
        if abs(sum(lambdas) - 1.0) > 1e-9:
            raise ValueError("weights must sum to one")
        self.lambdas = list(lambdas)

    def get(self, k, top_count):
        return self.lambdas

    def to_json(self):
        return {"scheme": "global", "lambdas": self.lambdas}


class BucketedWeights:
    name = "bucketed"

    def __init__(self, table, fallback):
        """table: {(k, bin): [lambda_1..lambda_k]}; fallback: FixedWeights used for a
        bucket that had no dev tokens (its weights are restricted to orders 1..k and
        renormalised)."""
        self.table = dict(table)
        self.fallback = fallback

    def get(self, k, top_count):
        lam = self.table.get((k, count_bin(top_count)))
        if lam is None:
            sub = self.fallback.lambdas[:k]
            s = sum(sub)
            lam = [x / s for x in sub]
            self.table[(k, count_bin(top_count))] = lam
        return lam

    def to_json(self):
        return {"scheme": "bucketed",
                "table": {f"{k},{b}": lam for (k, b), lam in sorted(self.table.items())},
                "fallback": self.fallback.lambdas}


def weights_from_json(d):
    if d["scheme"] == "global":
        return FixedWeights(d["lambdas"])
    table = {tuple(int(x) for x in key.split(",")): lam for key, lam in d["table"].items()}
    return BucketedWeights(table, FixedWeights(d["fallback"]))


def interpolate(probs, lam):
    """sum_n lambda_n P_n over the first len(lam) orders."""
    return sum(l * p for l, p in zip(lam, probs))


# ---------------------------------------------------------------------- EM
def em(rows, n_orders, tol=1e-7, max_iter=500):
    """rows: list of probability vectors (P_1..P_n_orders) for each held-out token.
    Returns (lambdas, iterations, log-likelihood history)."""
    lam = [1.0 / n_orders] * n_orders
    history = []
    prev = -math.inf
    for it in range(1, max_iter + 1):
        acc = [0.0] * n_orders
        ll = 0.0
        for p in rows:
            terms = [l * x for l, x in zip(lam, p)]
            s = sum(terms)
            ll += math.log(s)
            inv = 1.0 / s
            for j in range(n_orders):
                acc[j] += terms[j] * inv
        history.append(ll)
        lam = [a / len(rows) for a in acc]
        if ll - prev < tol * len(rows):
            break
        prev = ll
    return lam, it, history


def collect_rows(lm, sentences):
    """For every predicted token of the held-out sentences: (MLE vector, k, top_count)."""
    out = []
    for s in sentences:
        ids = lm.encode(s) + [1]                      # 1 == </s>
        hist = [0] * (ORDER - 1)                      # 0 == <s>
        for w in ids:
            probs, k, c = lm.order_stats(hist, w)
            out.append((probs, k, c))
            hist = hist[1:] + [w]
    return out


def tune_global(rows):
    """One weight vector over all 5 orders (unseen order -> P_n = 0)."""
    lam, it, hist = em([p for p, _, _ in rows], ORDER)
    return FixedWeights(lam), {"iterations": it, "loglik": hist[-1]}


def tune_bucketed(rows, fallback):
    """Separate EM per (k, count bin) bucket, over orders 1..k only."""
    buckets = {}
    for p, k, c in rows:
        buckets.setdefault((k, count_bin(c)), []).append(p[:k])
    table, info = {}, {}
    for key in sorted(buckets):
        k = key[0]
        if k == 1:
            table[key] = [1.0]
            info[key] = {"tokens": len(buckets[key]), "iterations": 0}
            continue
        lam, it, hist = em(buckets[key], k)
        table[key] = lam
        info[key] = {"tokens": len(buckets[key]), "iterations": it}
    return BucketedWeights(table, fallback), info


def logprob_rows(rows, weights):
    """Natural-log probability of every row under a weight scheme (-inf if zero)."""
    out = []
    for p, k, c in rows:
        x = interpolate(p, weights.get(k, c))
        out.append(math.log(x) if x > 0 else -math.inf)
    return out


def perplexity(logprobs):
    if any(x == -math.inf for x in logprobs):
        return math.inf
    return math.exp(-sum(logprobs) / len(logprobs))
