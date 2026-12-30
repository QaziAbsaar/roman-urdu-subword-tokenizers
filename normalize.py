"""Spelling fixer for Roman Urdu: maps spelling variants of a word to its most frequent spelling.

Learned from raw text without labels. Two words are joined when they have the same consonants,
the same kind of ending, a small spelling distance, and appear in similar contexts.

Usage: python normalize.py   (prints how well it works)
"""
import json
import random
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize as unit_length

# Whole words only: not "nd" in "2nd", nor "don" and "t" in "don't".
WORD = re.compile(r"(?<!\w)(?<!\w')[a-z]+(?!\w|'\w)")

# Chosen on the development list in test_normalize.py.
MIN_CONTEXT = 0.35    # context similarity needed between two common words
COMMON = 30           # below this count contexts are noisy, so less similarity is asked for
NASAL_CONTEXT = 0.70  # needed when only one word has a final n (logon/logo, but ho/hon)
NASAL_LENGTH = 5      # in shorter words the n marks the plural (thi/thin, ho/hon)
MAX_DISTANCE = 1.0    # spelling distance allowed when the contexts agree
FAR_CONTEXT = 0.70    # needed when the spelling distance is above 0.5
RARE_DISTANCE = 0.1   # spelling distance allowed per letter for rare and unseen words
LONG_CONTEXT = 0.2    # enough for words of 5 letters or more at that short distance
VERY_RARE = 5         # below this count contexts are never enough on their own
VOWELS = "aeiouy"
CLOSE = {frozenset(p) for p in ("ei", "ou", "ey", "iy")}


def squash(w):
    """Remove spelling differences that carry no meaning: sooo -> soo, ee -> i, oo -> u, q -> k, v -> w."""
    w = re.sub(r"(.)\1{2,}", r"\1\1", w)
    return w.replace("ee", "i").replace("oo", "u").replace("q", "k").replace("v", "w")


def skeleton(w):
    """Consonants only, without h, doubling and final n. A first vowel is kept as a, i or u."""
    s = squash(w)
    first = re.match("a?([ie])|a?([uo])|a", s)
    start = s[0] if not first else "i" if first[1] else "u" if first[2] else "a"
    s = start + re.sub("[aeiouyh]", "", s[1:])
    if len(s) > 1 and s[-1] == "n":
        s = s[:-1]
    return re.sub(r"(.)\1+", r"\1", s)


def ending(w):
    """Final vowel, which marks gender and number (karta, karti, karte). Ignores a final n."""
    end = re.search(r"([aeiouy]+)h?$", squash(re.sub("n$", "", w)))
    if not end:
        return ""
    return "e" if end[1][-1] in "ey" or end[1][-2:] in ("ai", "ei") else end[1][-1]


def distance(a, b, limit):
    """Edit distance where dropped vowels, dropped h and doubled letters are cheap. Infinite when above limit."""
    a, b = squash(a), squash(b)

    def gap(s, i):
        if i and s[i] == s[i - 1]:
            return 0.25
        around = s[max(i - 1, 0):i] + s[i + 1:i + 2]
        if s[i] == "y":  # a glide between vowels is optional (diya/dia), after a consonant it is not (gya/ga)
            return 0.5 if i and s[i - 1] in VOWELS else 0.8
        if s[i] in "aeiou":  # one of two vowels in a row is a syllable of its own (hua/ha)
            return 0.8 if set(around) & set("aeiou") - {s[i]} else 0.5
        return 0.5 if s[i] == "h" else 1

    def swap(x, y):
        if x == y:
            return 0
        if frozenset((x, y)) in CLOSE:
            return 0.3
        return 0.8 if x in VOWELS and y in VOWELS else 2

    row = [0]
    for j in range(len(b)):
        row.append(row[-1] + gap(b, j))
    for i in range(len(a)):
        new = [row[0] + gap(a, i)]
        for j in range(len(b)):
            new.append(min(row[j] + swap(a[i], b[j]), row[j + 1] + gap(a, i), new[-1] + gap(b, j)))
        if min(new) > limit:
            return np.inf
        row = new
    return row[-1] if row[-1] <= limit else np.inf


def nasal(w):
    """True for a final n after a vowel, often nasal and left out in writing."""
    return bool(re.search("[aeiouy]n$", w))


def context_vectors(docs, vocab, window=2, dim=100, n_context=2000):
    """PPMI + SVD word vectors from the words up to two places left and right."""
    index = {w: i for i, w in enumerate(vocab)}
    rows, cols = [], []
    for doc in docs:
        ids = [index[w] for w in doc]
        for k in range(1, window + 1):
            for left, right in zip(ids, ids[k:]):
                if left < n_context:
                    rows.append(right), cols.append(left)
                if right < n_context:
                    rows.append(left), cols.append(right + n_context)
    m = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(vocab), 2 * n_context))
    m = m.tocsr().tocoo()  # adds up repeated pairs
    word_n = np.bincount(m.row, m.data, len(vocab))
    ctx_n = np.bincount(m.col, m.data, 2 * n_context) ** 0.75
    m.data = np.maximum(0, np.log(m.data * ctx_n.sum() / (word_n[m.row] * ctx_n[m.col])))
    dim = max(1, min(dim, len(vocab) - 1))
    return unit_length(TruncatedSVD(dim, random_state=42).fit_transform(m.tocsr()))


def key(w):
    return skeleton(w), ending(w)


class Normalizer:
    def fit(self, texts):
        docs = [WORD.findall(t) for t in texts]
        counts = Counter(w for d in docs for w in d)
        vocab = sorted(counts, key=lambda w: (-counts[w], w))
        vec = context_vectors(docs, vocab)
        index = {w: i for i, w in enumerate(vocab)}
        self.map = {}
        blocks = defaultdict(list)
        # Most frequent first. A word is compared with canonical spellings only, so groups cannot chain.
        for w in vocab:
            n, block = counts[w], blocks[key(w)] if len(w) > 1 else []
            near = RARE_DISTANCE * len(w)
            need = LONG_CONTEXT if len(w) >= 5 else MIN_CONTEXT
            need = need * min(1, np.log(n) / np.log(COMMON)) if n > 1 else -1
            scored = []
            for c, sim in zip(block, vec[[index[c] for c in block]] @ vec[index[w]]):
                same_n = nasal(w) == nasal(c)
                if not same_n and max(len(w), len(c)) < NASAL_LENGTH:
                    continue
                if sim < (need if same_n else NASAL_CONTEXT):
                    continue
                # Spellings further apart need good evidence: enough sightings and similar contexts.
                limit = near if same_n else 0
                if n >= VERY_RARE and sim >= MIN_CONTEXT:
                    limit = MAX_DISTANCE if sim >= FAR_CONTEXT else 0.5
                d = distance(w, c, limit)
                if d < np.inf:
                    scored.append((d - sim, -counts[c], c))
            if scored:
                self.map[w] = min(scored)[2]
            else:
                self.map[w] = w
                block.append(w)
        self._index()
        return self

    def _index(self):
        """Canonical spellings by key, to look up unseen words."""
        self.blocks = defaultdict(list)
        for c in sorted(set(self.map.values())):
            if len(c) > 1:
                self.blocks[key(c)].append(c)

    def word(self, w):
        if w in self.map:
            return self.map[w]
        if not re.fullmatch("[a-z]{2,}", w):
            return w
        near = sorted((distance(w, c, RARE_DISTANCE * len(w)), c) for c in self.blocks.get(key(w), ())
                      if nasal(w) == nasal(c))
        if not near or near[0][0] == np.inf or (len(near) > 1 and near[1][0] == near[0][0]):
            return w  # nothing near, or two equally near spellings
        return near[0][1]

    def __call__(self, text):
        return WORD.sub(lambda m: self.word(m[0]), text)

    def groups(self):
        """Canonical spelling -> its other spellings, only for words that have any."""
        out = defaultdict(list)
        for w, c in self.map.items():
            if w != c:
                out[c].append(w)
        return dict(out)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.map, f)

    @classmethod
    def load(cls, path):
        norm = cls()
        with open(path) as f:
            norm.map = json.load(f)
        norm._index()
        return norm


def main():
    from classifiers import split
    from run import SEED, load_data
    from test_normalize import dev_quality, heldout

    train, _ = split(load_data())
    norm = Normalizer().fit(train["text"])
    groups = norm.groups()
    print(f"Training sentences: {len(train)}")
    print(f"Groups: {len(groups)}")
    print(f"Vocabulary: {len(norm.map)} -> {len(set(norm.map.values()))}")

    (merged, same), (wrong, different) = dev_quality(norm)
    print(f"Development merge recall: {len(merged)}/{len(same)} = {len(merged) / len(same):.1%}")
    print(f"Development false merges: {len(wrong)}/{len(different)} = {len(wrong) / len(different):.1%}")
    print("  wrongly merged:", ", ".join("/".join(p) for p in wrong))

    print("Held-out VARIANTS (pairs on the same spelling):")
    results = heldout(norm)
    for name, (hit, total, forms) in results.items():
        print(f"  {name:10} {hit}/{total}  " + "  ".join(f"{w}>{c}" for w, c in forms.items()))
    hit, total = (sum(r[i] for r in results.values()) for i in (0, 1))
    print(f"  all pairs  {hit}/{total} = {hit / total:.1%}")

    print("Random sample of 40 groups:")
    for c in random.Random(SEED).sample(sorted(groups), 40):
        print(f"  {c}: {', '.join(groups[c])}")


if __name__ == "__main__":
    main()
