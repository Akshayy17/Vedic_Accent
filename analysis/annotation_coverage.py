#!/usr/bin/env python3
"""How many words carry each kind of grammar, and the effect of the dependency label where it exists.

Writes results/<script>/annotation_coverage.csv and results/<script>/syntax_subset.csv.
The subset comparison uses the paired hymn bootstrap of build_results.py.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.build_results import DRAWS, align_words, read_lines, seeds, write_csv  # noqa: E402
from vedic_accent.data import SPLITS, feature_value, load_split  # noqa: E402
from vedic_accent.model import ALL_FEATURES  # noqa: E402
from vedic_accent.text import canonical  # noqa: E402

SYSTEMS = {"BiLSTM": seeds("letters_only"), "BiLSTM + Morphology": seeds("morphology"), "BiLSTM + Grammar": seeds("grammar"),
           "BiLSTM + Grammar + Head": seeds("grammar_head"), "ByT5-Sanskrit": ["byt5_sanskrit_full"]}
PAIRS = [("BiLSTM + Grammar", "BiLSTM + Morphology"), ("BiLSTM + Grammar + Head", "BiLSTM + Morphology")]


def main():
    for script in ("iast", "deva"):
        rows, out = [], ROOT / "results" / script
        for split in SPLITS:
            words = [w for r in load_split(script, split) for w in r["words"] if w["units"]]
            for name in ALL_FEATURES + ("head",):
                n = sum(bool(w["head"]) if name == "head" else feature_value(w, name) is not None for w in words)
                rows.append([split, name, n, len(words), f"{n / len(words):.5f}"])
        write_csv(out / "annotation_coverage.csv", ["split", "field", "words_with_value", "words", "share"], rows)

        test = load_split(script, "test")
        hymns = sorted({r["stanza"].rsplit(".", 1)[0] for r in test})
        index = {h: i for i, h in enumerate(hymns)}
        weights = np.random.default_rng(0).multinomial(len(hymns), [1 / len(hymns)] * len(hymns), size=DRAWS).astype(float)
        gold = [canonical(r["text_accented"], script).split() for r in test]
        groups = [["with dependency label" if w["deprel"] else "without dependency label" for w in r["words"] if w["units"]] for r in test]
        rows = []
        for group in ("with dependency label", "without dependency label"):
            size = np.zeros(len(hymns))
            hits = {s: np.zeros(len(hymns)) for s in SYSTEMS}
            for r, g in zip(test, groups):
                size[index[r["stanza"].rsplit(".", 1)[0]]] += g.count(group)
            for s, files in SYSTEMS.items():
                for f in files:
                    for r, words, g, line in zip(test, gold, groups, read_lines(ROOT / "results/predictions" / script / f"{f}.txt.gz")):
                        pred = align_words(words, canonical(line, script).split())
                        hits[s][index[r["stanza"].rsplit(".", 1)[0]]] += sum(a == b and k == group for a, b, k in zip(words, pred, g)) / len(files)
                rows.append([group, int(size.sum()), s, "", f"{hits[s].sum() / size.sum():.5f}", "", ""])
            for a, b in PAIRS:
                draws = (weights @ (hits[a] - hits[b])) / (weights @ size)
                low, high = np.percentile(draws, [2.5, 97.5])
                rows.append([group, int(size.sum()), a, b, f"{(hits[a] - hits[b]).sum() / size.sum():.5f}", f"{low:.5f}", f"{high:.5f}"])
        write_csv(out / "syntax_subset.csv", ["words_in_group", "words", "system", "minus", "word_accuracy_or_difference", "ci_low", "ci_high"], rows)
        print(f"results/{script}: annotation_coverage.csv, syntax_subset.csv")


if __name__ == "__main__":
    main()
