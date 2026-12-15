"""Check the Milestone 4 speed-ups on the real model and time them.

  * fast_distribution and top_k (used by beam search) give exactly the Milestone 3 floats,
    so beam search is unchanged;
  * the two-level binning layout of gen1 gives every word exactly its probability (to
    1e-12), so gen1 samples from the same distribution (other draws for the same seed).

    python code/check_fast_sampler.py          # -> runs/check_fast_sampler.txt
"""

import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))

import generators
from generate import load
from test_fast_distribution import m3_fast_distribution, m3_top_k

PREFIXES = ["the capital of canada is", "the population of dili is", "the currency of kenya is",
            "the mayor of harare is", "barcelona is a city in", "the city was founded in"]


def main():
    t0 = time.time()
    model = load()
    print(f"model loaded in {time.time() - t0:.0f}s")
    banned = model.default_banned()
    n_hist = n_vals = 0
    worst = 0.0
    for p in PREFIXES:
        ids = model.lm.encode(p.split())
        for i in range(len(ids) + 1):
            hist = model.lm.history(ids[:i])
            new, old = model.fast_distribution(hist), m3_fast_distribution(model, hist)
            assert list(new) == list(old) and all(new[w] == old[w] for w in old), (p, i)
            for k in (1, 5, 10):
                assert model.top_k(hist, k, banned) == m3_top_k(model, hist, k, banned)
            cids, cedges, scale, uids, ucum = generators.two_level_bins(model, hist, banned)
            width = {}
            for j, w in enumerate(cids):
                width[w] = width.get(w, 0.0) + cedges[j] - (cedges[j - 1] if j else 0.0)
            for j, w in enumerate(uids):
                width[w] = width.get(w, 0.0) + scale * (ucum[j] - (ucum[j - 1] if j else 0))
            for w, pr in old.items():
                if w not in banned:
                    worst = max(worst, abs(width.get(w, 0.0) - pr))
            n_hist += 1
            n_vals += len(old)
    print(f"{n_hist} histories, {n_vals:,} probabilities: fast_distribution and top_k "
          f"identical to Milestone 3 (exact float equality); two-level bin widths equal "
          f"P(w | h), largest difference {worst:.1e}")

    def timed(fn):
        t = time.time()
        out = [fn(model.lm.encode(p.split()), s) for p in PREFIXES for s in range(3)]
        return out, time.time() - t

    _, t_new = timed(lambda ids, s: generators.sample_binning(model, ids, random.Random(s), 12))
    _, t_old = timed(lambda ids, s: generators.sample_binning_m3(model, ids, random.Random(s), 12))
    print(f"gen1, 18 samples of 12 tokens: Milestone 3 layout {t_old:.1f}s, two-level "
          f"{t_new:.1f}s (x{t_old / t_new:.1f})")
    b_new, t_bn = timed(lambda ids, s: generators.beam_search(model, ids, k=5, max_len=12))
    top = model.top_k
    model.top_k = lambda h, k, banned=(): m3_top_k(model, h, k, banned)
    b_old, t_bo = timed(lambda ids, s: generators.beam_search(model, ids, k=5, max_len=12))
    model.top_k = top
    assert [c.words for c in b_new] == [c.words for c in b_old]
    print(f"beam search k = 5, 18 runs: identical output; Milestone 3 top_k {t_bo:.1f}s, "
          f"Milestone 4 {t_bn:.1f}s (x{t_bo / t_bn:.1f})")
    for p in PREFIXES[:3]:
        rng = random.Random(1)
        print(f"  gen1 sample: {p} | "
              f"{' '.join(generators.sample_binning(model, model.lm.encode(p.split()), rng, 12).words)}")


if __name__ == "__main__":
    main()
