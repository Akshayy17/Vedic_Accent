"""Alignment of the words of an edition to the tokens of the Digital Corpus of Sanskrit (DCS).

All words of one hymn are aligned at once with dynamic programming, so that one spelling
difference cannot shift the words after it. An edition word is matched to one to three
consecutive DCS tokens (DCS splits compounds) or stays without a match.
"""
import unicodedata

from rapidfuzz.distance import Indel

from .text import _protect, _unprotect

MAX_JOIN = 3            # DCS tokens that may form one edition word
BAND = 40               # largest distance from the diagonal, in tokens
COST_NO_MATCH = 0.9     # edition word without DCS token
COST_SKIP = 0.3         # unused DCS token
MIN_SIMILARITY = 0.6    # weaker matches give no grammar

_SAME_SOUND = str.maketrans({"ḻ": "ḍ", "ḹ": "ḍ", "ṃ": "m", "ṁ": "m", "~": "", "ḷ": "ḍ"})


def plain_form(word):
    """Spelling used for comparison: no accents, no length marks, no punctuation."""
    letters = unicodedata.normalize("NFD", _protect(word))
    text = _unprotect("".join(c for c in letters if unicodedata.category(c) != "Mn"))
    text = text.translate(_SAME_SOUND)
    return "".join(c for c in text if c.isalnum()).lower()


def align_hymn(words, tokens):
    """Match plain word forms to plain token forms.

    Returns one entry per word: (first token, number of tokens, similarity) or None.
    """
    n, m = len(words), len(tokens)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    slope = m / n if n else 1.0

    for i in range(n + 1):
        center = int(round(i * slope))
        for j in range(max(0, center - BAND), min(m, center + BAND) + 1):
            if i == 0 and j == 0:
                continue
            best, step = inf, None
            if j > 0 and cost[i][j - 1] + COST_SKIP < best:
                best, step = cost[i][j - 1] + COST_SKIP, 0
            if i > 0:
                if cost[i - 1][j] + COST_NO_MATCH < best:
                    best, step = cost[i - 1][j] + COST_NO_MATCH, -1
                for k in range(1, min(MAX_JOIN, j) + 1):
                    before = cost[i - 1][j - k]
                    if before == inf:
                        continue
                    c = before + (1.0 - Indel.normalized_similarity(words[i - 1], "".join(tokens[j - k:j])))
                    if c < best:
                        best, step = c, k
            cost[i][j], back[i][j] = best, step

    result = [None] * n
    i, j = n, m if cost[n][m] < inf else min(range(m + 1), key=lambda x: cost[n][x])
    while (i > 0 or j > 0) and back[i][j] is not None:
        step = back[i][j]
        if step == 0:
            j -= 1
        elif step == -1:
            i -= 1
        else:
            result[i - 1] = (j - step, step, Indel.normalized_similarity(words[i - 1], "".join(tokens[j - step:j])))
            i, j = i - 1, j - step
    return result
