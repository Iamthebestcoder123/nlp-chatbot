"""N-gram counts (orders 1..5), MLE estimates and linear interpolation.

Conventions (identical to the course toy corpus):
  * every sentence is padded with ORDER-1 = 4 start symbols <s> and one end symbol </s>;
  * every word and the final </s> is predicted, <s> never is, so the vocabulary that
    probabilities are distributed over is every type except <s> (</s> included);
  * for every predicted token we count one n-gram per order: the n-1 tokens before it
    (padding included) followed by the token, so every order's counts sum to N;
  * c(context) is the number of predicted tokens that follow the context (the sum of its
    group), not the number of times the context string occurs;
  * P_n(w | context) = c(context w) / c(context), and P_1(w) = c(w) / N.

Words are mapped to integer ids and an n-gram is stored as one Python int that packs its
ids, B bits each (B = bit length of the largest id). With that packing the context of an
n-gram key k is k >> B and its (n-1)-gram suffix is k & mask, so every lower-order count
can be derived from the 5-gram counts alone. The saved model therefore only stores the
5-gram counts plus the vocabulary.

Probabilities are combined over a sentence as natural-log values (model.py, interpolation.py).
"""

import array
import bisect
import json
import lzma
import struct
from collections import Counter

ORDER = 5
BOS, EOS, UNK = "<s>", "</s>", "<unk>"
BOS_ID, EOS_ID, UNK_ID = 0, 1, 2

MAGIC = b"NGLM1\n"


class NGramLM:
    def __init__(self, vocab, counts5, min_count):
        """vocab: list of tokens indexed by id (vocab[0] is <s>, vocab[1] is </s>,
        vocab[2] is <unk> when min_count > 1). counts5: dict packed 5-gram -> count."""
        self.vocab = vocab
        self.word2id = {w: i for i, w in enumerate(vocab)}
        self.min_count = min_count
        self.has_unk = len(vocab) > UNK_ID and vocab[UNK_ID] == UNK
        self.bits = max(1, (len(vocab) - 1).bit_length())
        self._build_lower_orders(counts5)
        self._sorted_keys = {}

    # ------------------------------------------------------------------ building
    @classmethod
    def train(cls, sentences, min_count=2):
        """sentences: iterable of token lists. Words seen fewer than min_count times
        are replaced by <unk> (no <unk> type at all when min_count == 1)."""
        sentences = [list(s) for s in sentences]
        freq = Counter(w for s in sentences for w in s)
        for special in (BOS, EOS, UNK):
            if special in freq:
                raise ValueError(f"corpus already contains reserved token {special}")
        kept = sorted((w for w, c in freq.items() if c >= min_count),
                      key=lambda w: (-freq[w], w))
        vocab = [BOS, EOS] + ([UNK] if min_count > 1 else []) + kept
        lm = cls.__new__(cls)
        lm.vocab = vocab
        lm.word2id = {w: i for i, w in enumerate(vocab)}
        lm.min_count = min_count
        lm.has_unk = min_count > 1
        lm.bits = max(1, (len(vocab) - 1).bit_length())
        counts5 = Counter()
        for s in sentences:
            ids = [BOS_ID] * (ORDER - 1) + lm.encode(s) + [EOS_ID]
            for i in range(ORDER - 1, len(ids)):
                counts5[lm.pack(ids[i - ORDER + 1:i + 1])] += 1
        lm._build_lower_orders(counts5)
        lm._sorted_keys = {}
        return lm

    def _build_lower_orders(self, counts5):
        """counts[n]: packed n-gram -> count; ctx[n]: packed (n-1)-gram context -> c(context)."""
        B = self.bits
        self.counts = {ORDER: dict(counts5)}
        for n in range(ORDER - 1, 0, -1):
            mask = (1 << (n * B)) - 1
            lower = {}
            for k, c in counts5.items():
                k &= mask
                lower[k] = lower.get(k, 0) + c
            self.counts[n] = lower
        self.ctx = {}
        for n in range(2, ORDER + 1):
            totals = {}
            for k, c in self.counts[n].items():
                h = k >> B
                totals[h] = totals.get(h, 0) + c
            self.ctx[n] = totals
        self.N = sum(self.counts[1].values())
        self.ctx[1] = {0: self.N}

    # ------------------------------------------------------------------ ids
    def pack(self, ids):
        k = 0
        for i in ids:
            k = (k << self.bits) | i
        return k

    def encode(self, tokens):
        """Map tokens to ids, unknown words to <unk>."""
        get = self.word2id.get
        out = []
        for w in tokens:
            i = get(w)
            if i is None or i == BOS_ID:
                if not self.has_unk:
                    raise KeyError(f"out-of-vocabulary token {w!r} and the model has no <unk>")
                i = UNK_ID
            out.append(i)
        return out

    def history(self, prefix_ids):
        """Last ORDER-1 ids of the padded prefix."""
        h = [BOS_ID] * (ORDER - 1) + list(prefix_ids)
        return h[len(h) - (ORDER - 1):]

    def predict_ids(self):
        """Ids that probabilities are distributed over: everything except <s>."""
        return range(1, len(self.vocab))

    # ------------------------------------------------------------------ MLE
    def context_count(self, n, hist):
        """c(context) for order n, where context = last n-1 ids of hist (0 if unseen)."""
        if n == 1:
            return self.N
        return self.ctx[n].get(self.pack(hist[len(hist) - (n - 1):]), 0)

    def ngram_count(self, n, hist, w):
        ctx = hist[len(hist) - (n - 1):] if n > 1 else []
        return self.counts[n].get(self.pack(ctx + [w]), 0)

    def mle(self, n, hist, w):
        """P_n(w | context); None if the context was never seen (MLE undefined)."""
        c_ctx = self.context_count(n, hist)
        if c_ctx == 0:
            return None
        return self.ngram_count(n, hist, w) / c_ctx

    def order_stats(self, hist, w):
        """MLE of every order for token w after hist, plus the highest order k whose
        context was seen and c(that context). probs[n-1] is P_n (0.0 if unseen)."""
        B = self.bits
        probs = [0.0] * ORDER
        probs[0] = self.counts[1].get(w, 0) / self.N
        k, top_count = 1, self.N
        ctx_key = 0
        for n in range(2, ORDER + 1):
            ctx_key |= hist[ORDER - n] << ((n - 2) * B)   # prepend one more history id
            c_ctx = self.ctx[n].get(ctx_key, 0)
            if c_ctx == 0:
                break                                 # longer contexts are unseen too
            probs[n - 1] = self.counts[n].get((ctx_key << B) | w, 0) / c_ctx
            k, top_count = n, c_ctx
        return probs, k, top_count

    # ------------------------------------------------------------------ continuations
    def followers(self, n, hist):
        """Ids w with c(context w) > 0 for order n >= 2 (binary search on sorted keys)."""
        keys = self._sorted_keys.get(n)
        if keys is None:
            keys = self._sorted_keys[n] = sorted(self.counts[n])
        B = self.bits
        ctx_key = self.pack(hist[len(hist) - (n - 1):])
        lo = bisect.bisect_left(keys, ctx_key << B)
        hi = bisect.bisect_left(keys, (ctx_key + 1) << B)
        mask = (1 << B) - 1
        return [keys[i] & mask for i in range(lo, hi)]

    def follower_keys(self, n, hist):
        """(id, packed n-gram key) of every follower of the order-n context (Milestone 4:
        lets model.fast_distribution read counts[n][key] without re-packing)."""
        keys = self._sorted_keys.get(n)
        if keys is None:
            keys = self._sorted_keys[n] = sorted(self.counts[n])
        B = self.bits
        ctx_key = self.pack(hist[len(hist) - (n - 1):])
        lo = bisect.bisect_left(keys, ctx_key << B)
        hi = bisect.bisect_left(keys, (ctx_key + 1) << B)
        mask = (1 << B) - 1
        return [(keys[i] & mask, keys[i]) for i in range(lo, hi)]

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        """Vocabulary as JSON + 5-gram counts as six uint32 columns, LZMA-compressed."""
        B = self.bits
        mask = (1 << B) - 1
        items = sorted(self.counts[ORDER].items())
        cols = [array.array("I") for _ in range(ORDER + 1)]
        for k, c in items:
            for j in range(ORDER):
                cols[j].append((k >> ((ORDER - 1 - j) * B)) & mask)
            cols[ORDER].append(c)
        header = json.dumps({"order": ORDER, "min_count": self.min_count,
                             "vocab": self.vocab, "n5": len(items)}).encode("utf-8")
        with lzma.open(path, "wb", preset=6) as f:
            f.write(MAGIC)
            f.write(struct.pack("<Q", len(header)))
            f.write(header)
            for col in cols:
                if col.itemsize != 4:
                    raise RuntimeError("platform array('I') is not 32-bit")
                f.write(col.tobytes())

    @classmethod
    def load(cls, path):
        with lzma.open(path, "rb") as f:
            if f.read(len(MAGIC)) != MAGIC:
                raise ValueError(f"{path} is not a saved NGramLM")
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen).decode("utf-8"))
            n5 = header["n5"]
            cols = []
            for _ in range(ORDER + 1):
                col = array.array("I")
                col.frombytes(f.read(4 * n5))
                cols.append(col)
        vocab = header["vocab"]
        bits = max(1, (len(vocab) - 1).bit_length())
        counts5 = {}
        for row in zip(*cols):
            k = 0
            for i in row[:ORDER]:
                k = (k << bits) | i
            counts5[k] = row[ORDER]
        return cls(vocab, counts5, header["min_count"])


def read_sentences(path):
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]
