"""The scores reported in the paper.

Two kinds of output are scored:
  score_labels  systems that label the units of each given word (BiLSTM)
  score_text    systems that write the whole verse out (ByT5)

Both return the same fields. One difference matters when the numbers are compared:
"wer" counts letters or syllables for labelled output and whole words for written-out
text. "wer_words" counts whole words for both.
"""
from difflib import SequenceMatcher

import numpy as np
from rapidfuzz.distance import Levenshtein

from .text import LABELS, MARKS, canonical, extract_marks, split_units

FIELDS = ("words", "words_correct", "wer_ref", "wer_edits", "chars", "char_edits", "marks", "mark_edits",
          "verses", "verses_correct", "text_words", "text_word_edits")


def _confusion(pairs, script):
    index = {label: i for i, label in enumerate(LABELS[script])}
    table = np.zeros((len(index), len(index)), dtype=np.int64)
    for gold, pred in pairs:
        table[index[gold], index[pred]] += 1
    return table


def _whole_words(gold, pred, script):
    gold, pred = canonical(gold, script).split(), canonical(pred, script).split()
    return len(gold), Levenshtein.distance(gold, pred)


def label_counts(record, line, script):
    """Counts of one verse for labelled output. `line` holds the words joined by single spaces."""
    predicted = line.split(" ")
    if len(predicted) != len(record["words"]):
        raise ValueError(f"{record['stanza']}: {len(record['words'])} words, but {len(predicted)} predicted")
    pairs, gold_units, pred_units, correct = [], [], [], 0
    for word, text in zip(record["words"], predicted):
        units = split_units(text, script)
        if [u for u, _ in units] != word["units"]:
            raise ValueError(f"{record['stanza']}: the letters of {word['word_unaccented']!r} were changed")
        labels = [label for _, label in units]
        correct += labels == word["labels"]
        pairs += zip(word["labels"], labels)
        gold_units += [u + MARKS[script][lab] for u, lab in zip(word["units"], word["labels"])]
        pred_units += [u + MARKS[script][lab] for u, lab in zip(word["units"], labels)]
    gold_marks = [g for g, _ in pairs if g != "none"]
    pred_marks = [p for _, p in pairs if p != "none"]
    gold_chars, pred_chars = "".join(gold_units), "".join(pred_units)
    n, edits = _whole_words(record["text_accented"], line, script)
    return _confusion(pairs, script), (
        len(record["words"]), correct, max(len(gold_units), 1), Levenshtein.distance(gold_units, pred_units),
        max(len(gold_chars), 1), Levenshtein.distance(gold_chars, pred_chars),
        max(len(gold_marks), 1), Levenshtein.distance(gold_marks, pred_marks),
        1, int(correct == len(record["words"])), n, edits)


def text_counts(gold, pred, script):
    """Counts of one verse for written-out text."""
    gold_words, pred_words = gold.split(), pred.split()
    gold_units = [pair for w in gold_words for pair in split_units(w, script)]
    pred_units = [pair for w in pred_words for pair in split_units(w, script)]
    # Units of both texts are matched on their letters. A gold unit that is missing
    # from the prediction counts as predicted "none".
    matcher = SequenceMatcher(None, [u for u, _ in gold_units], [u for u, _ in pred_units], autojunk=False)
    matched = {b.a + k: pred_units[b.b + k][1] for b in matcher.get_matching_blocks() for k in range(b.size)}
    pairs = [(label, matched.get(i, "none")) for i, (_, label) in enumerate(gold_units)]
    gold_marks, pred_marks = extract_marks(gold, script), extract_marks(pred, script)
    correct = sum(g == p for g, p in zip(gold_words, pred_words))
    n, edits = _whole_words(gold, pred, script)
    return _confusion(pairs, script), (
        max(len(gold_words), 1), correct, max(len(gold_words), 1), Levenshtein.distance(gold_words, pred_words),
        max(len(gold), 1), Levenshtein.distance(gold, pred),
        max(len(gold_marks), 1), Levenshtein.distance(gold_marks, pred_marks),
        1, int(gold_words == pred_words), n, edits)


def summarize(confusion, counts, script):
    """Turn summed counts into the reported scores."""
    c, n = np.asarray(confusion, dtype=float), dict(zip(FIELDS, counts))
    hits = np.diag(c)
    precision, recall = hits / np.maximum(c.sum(0), 1), hits / np.maximum(c.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "macro_f1": float(f1.mean()), "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "unit_accuracy": float(hits.sum() / c.sum()),
        "word_accuracy": n["words_correct"] / n["words"],
        "verse_accuracy": n["verses_correct"] / n["verses"],
        "wer": n["wer_edits"] / n["wer_ref"], "cer": n["char_edits"] / n["chars"], "der": n["mark_edits"] / n["marks"],
        "wer_words": n["text_word_edits"] / n["text_words"],
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                              "support": int(c[i].sum())} for i, label in enumerate(LABELS[script])},
        "confusion": np.asarray(confusion).tolist(),
    }


def _total(items, script):
    items = list(items)
    return summarize(sum(c for c, _ in items), [sum(x) for x in zip(*(n for _, n in items))], script)


def score_labels(records, lines, script):
    if len(records) != len(lines):
        raise ValueError(f"{len(records)} verses, but {len(lines)} predictions")
    return _total((label_counts(r, line, script) for r, line in zip(records, lines)), script)


def score_text(gold, pred, script):
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} verses, but {len(pred)} predictions")
    return _total((text_counts(g, p, script) for g, p in zip(gold, pred)), script)
