#!/usr/bin/env python3
"""Compute every reported number.

Input:  results/runs.csv                              (scores logged at the end of every run)
        results/predictions/<script>/<system>.txt.gz  (one accented verse per line, test order)
Output: results/<script>/*.csv and results/<script>/summary.json

The scores of the paper are the averages of the logged scores. Everything else (intervals,
error analysis, word lookup) is computed from the predictions.

Confidence intervals: hymns of the test set are drawn with replacement 10,000 times;
the interval covers the middle 95% of the resampled values. Differences between two
systems use the same draws for both (paired bootstrap).

Usage: python analysis/build_results.py iast
"""
import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from vedic_accent.data import load_split  # noqa: E402
from vedic_accent.metrics import FIELDS, label_counts, summarize, text_counts  # noqa: E402
from vedic_accent.text import canonical, split_units, strip_accents  # noqa: E402

SEEDS = (17, 18, 19)
DRAWS = 10_000
METRICS = ("macro_f1", "unit_accuracy", "word_accuracy", "verse_accuracy", "wer", "wer_words", "cer", "der")
STEPS = ("case", "upos", "deprel", "tense", "person", "gender", "number", "mood")


def seeds(name):
    return [f"bilstm_{name}_seed{s}" for s in SEEDS]


SYSTEMS = {
    "Word lookup": ["word_lookup"],
    "BiLSTM": seeds("letters_only"),
    "BiLSTM + Morphology": seeds("morphology"),
    "BiLSTM + Grammar": seeds("grammar"),
    "BiLSTM + Grammar + Head": seeds("grammar_head"),
    "BiLSTM + Grammar, grammar removed at test time": seeds("grammar_input_removed"),
    **{f"Step {i}: + {f}": seeds(f"step{i}") for i, f in enumerate(STEPS, 1)},
    "ByT5-Sanskrit LoRA": ["byt5_sanskrit_lora"],
    "ByT5-Sanskrit": ["byt5_sanskrit_full"],
}
ANALYSED = ("Word lookup", "BiLSTM", "BiLSTM + Grammar", "ByT5-Sanskrit")
COMPARISONS = [
    ("BiLSTM + Morphology", "BiLSTM"),
    ("BiLSTM + Grammar", "BiLSTM + Morphology"),
    ("BiLSTM + Grammar + Head", "BiLSTM + Grammar"),
    ("BiLSTM + Grammar", "BiLSTM"),
    ("ByT5-Sanskrit", "BiLSTM + Grammar"),
]


def read_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read().split("\n")[:-1]


def write_lines(path, lines):
    with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
        g.write(("\n".join(lines) + "\n").encode("utf-8"))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def word_forms(train, script):
    """How each unaccented word form is accented in the training verses."""
    forms = defaultdict(Counter)
    for record in train:
        for word in canonical(record["text_accented"], script).split():
            forms[strip_accents(word, script)][word] += 1
    return forms


def hymn_table(records, lines, written_text, hymn_ids, n_hymns, script):
    """Counts per hymn as one matrix: 9 confusion cells, then the fields of metrics.FIELDS."""
    table = np.zeros((n_hymns, 9 + len(FIELDS)))
    for h, record, line in zip(hymn_ids, records, lines):
        confusion, counts = (text_counts(record["text_accented"], line, script) if written_text
                             else label_counts(record, line, script))
        table[h] += np.concatenate([confusion.ravel(), counts])
    return table


def metrics_from_sums(s):
    """The scores for each row of summed counts (vectorised form of metrics.summarize)."""
    c = s[:, :9].reshape(-1, 3, 3)
    hits = np.einsum("ijj->ij", c)
    precision, recall = hits / np.maximum(c.sum(1), 1), hits / np.maximum(c.sum(2), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    n = dict(zip(FIELDS, s[:, 9:].T))
    return np.stack([f1.mean(1), hits.sum(1) / c.sum((1, 2)), n["words_correct"] / n["words"], n["verses_correct"] / n["verses"],
                     n["wer_edits"] / n["wer_ref"], n["text_word_edits"] / n["text_words"], n["char_edits"] / n["chars"],
                     n["mark_edits"] / n["marks"]], axis=1)


def use_logged_scores(run, row, name):
    """Replace the recomputed scores of a run by the logged ones. Both must agree."""
    for m in ("macro_f1", "unit_accuracy", "word_accuracy", "wer", "cer", "der"):
        if abs(run[m] - float(row[m])) > 5e-4:
            raise SystemExit(f"{name}: {m} is {run[m]:.4f}, but {row[m]} was logged")
        run[m] = float(row[m])
    for label, values in zip(run["per_class"].values(), ("none", "acute_or_anudatta", "grave_or_svarita")):
        for k in ("precision", "recall", "f1"):
            label[k] = float(row[f"{values}_{k}"])


def align_words(gold, pred):
    """For each gold word the predicted word at the same place, or None."""
    if len(gold) == len(pred):
        return list(pred)
    out = [None] * len(gold)
    for op in Levenshtein.opcodes(gold, pred):
        if op.tag in ("equal", "replace"):
            for i, j in zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end)):
                out[i] = pred[j]
    return out


def error_type(gold, pred, script):
    if pred is None:
        return "letters changed"
    g, p = split_units(gold, script), split_units(pred, script)
    if [u for u, _ in g] != [u for u, _ in p]:
        return "letters changed"
    gm = [(i, lab) for i, (_, lab) in enumerate(g) if lab != "none"]
    pm = [(i, lab) for i, (_, lab) in enumerate(p) if lab != "none"]
    if gm == pm:
        return "correct"
    if not gm:
        return "mark on unmarked word"
    if not pm:
        return "all marks missing"
    if len(pm) > len(gm):
        return "too many marks"
    if len(pm) < len(gm):
        return "too few marks"
    return "wrong place" if [i for i, _ in gm] != [i for i, _ in pm] else "wrong mark"


ERROR_TYPES = ("wrong place", "too many marks", "too few marks", "mark on unmarked word",
               "all marks missing", "wrong mark", "letters changed")


VOWELS = set("aāiīuūeo") | {"r̥", "r̥̄", "l̥"}


def syllable_count(units, script):
    """Number of syllables: vowels in Roman text (ai and au count once), aksharas in Devanagari."""
    if script == "deva":
        return len(units)
    pairs = zip(units, units[1:] + [""])
    return sum(u in VOWELS for u in units) - sum(a == "a" and b in ("i", "u") for a, b in pairs)


def slices_of(word, accented, form_counts, verse_position, book, script):
    """Names of the groups a test word belongs to."""
    feats = word["feats"]
    out = [("part of speech", word["upos"] or "no grammar found"), ("book", f"{book:02d}")]
    n = syllable_count(word["units"], script)
    out.append(("syllables", str(n) if n < 8 else "8 or more"))
    if not form_counts:
        out.append(("word form in training", "never seen"))
    elif len(form_counts) == 1:
        out.append(("word form in training", "seen, one accentuation"))
    else:
        out.append(("word form in training", "seen, several accentuations"))
    if script != "iast":
        # In Devanagari a word without its own accent can still carry marks caused by its
        # neighbours, so "accented" cannot be read off the marks of the word.
        return out
    status = "accented" if accented else "unaccented"
    if word["upos"] == "VERB" and feats.get("person"):
        out.append(("finite verb", status))
    if feats.get("case") == "Voc":
        out.append(("vocative", status))
        out.append(("vocative position", "first word of verse" if verse_position == 0 else "later in verse"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", choices=("iast", "deva"))
    script = parser.parse_args().script
    pred_dir, out_dir = ROOT / "results" / "predictions" / script, ROOT / "results" / script
    out_dir.mkdir(parents=True, exist_ok=True)

    train, test = load_split(script, "train"), load_split(script, "test")
    gold = [r["text_accented"] for r in test]
    forms = word_forms(train, script)
    write_lines(pred_dir / "word_lookup.txt.gz", [
        " ".join(forms[w["word_unaccented"]].most_common(1)[0][0] if w["word_unaccented"] in forms else w["word_unaccented"]
                 for w in record["words"]) for record in test])
    with open(ROOT / "results" / "runs.csv", encoding="utf-8") as f:
        logged = {row["run"]: row for row in csv.DictReader(f) if row["script"] == script}

    hymns = [r["stanza"].rsplit(".", 1)[0] for r in test]
    hymn_index = {h: i for i, h in enumerate(sorted(set(hymns)))}
    hymn_ids = [hymn_index[h] for h in hymns]
    rng = np.random.default_rng(0)
    weights = rng.multinomial(len(hymn_index), [1 / len(hymn_index)] * len(hymn_index), size=DRAWS).astype(float)

    summary, draws, preds = {"test_hymns": len(hymn_index), "test_verses": len(test), "systems": {}}, {}, {}
    for system, files in SYSTEMS.items():
        paths = [pred_dir / f"{f}.txt.gz" for f in files]
        if not all(p.is_file() for p in paths):
            print(f"skipped {system}: predictions not available")
            continue
        runs, run_draws = [], []
        for path in paths:
            lines = read_lines(path)
            if len(lines) != len(gold):
                raise SystemExit(f"{path}: {len(lines)} lines, expected {len(gold)}")
            preds.setdefault(system, []).append(lines)
            table = hymn_table(test, lines, system.startswith("ByT5"), hymn_ids, len(hymn_index), script)
            total = table.sum(0)
            runs.append(summarize(total[:9].reshape(3, 3).astype(int), total[9:], script))
            assert np.allclose(metrics_from_sums(total[None])[0], [runs[-1][m] for m in METRICS])
            if path.name.split(".")[0] in logged:
                use_logged_scores(runs[-1], logged[path.name.split(".")[0]], path.name)
            run_draws.append(metrics_from_sums(weights @ table))
        draws[system] = np.mean(run_draws, axis=0)
        low, high = np.percentile(draws[system], [2.5, 97.5], axis=0)
        entry = {"runs": len(runs)}
        for i, m in enumerate(METRICS):
            values = [r[m] for r in runs]
            entry[m] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                        "ci_low": float(low[i]), "ci_high": float(high[i]), "values": values}
        entry["per_class"] = {lab: {k: float(np.mean([r["per_class"][lab][k] for r in runs])) for k in ("precision", "recall", "f1", "support")}
                              for lab in runs[0]["per_class"]}
        entry["confusion"] = np.mean([r["confusion"] for r in runs], axis=0).tolist()
        summary["systems"][system] = entry
        heights, edges = np.histogram(100 * draws[system][:, METRICS.index("word_accuracy")], bins=np.arange(0, 100.05, 0.1))
        entry["bootstrap_word_accuracy"] = {f"{e:.1f}": int(h) for h, e in zip(heights, edges) if h}

    write_csv(out_dir / "main_results.csv", ["system", "runs"] + [f"{m}{s}" for m in METRICS for s in ("", "_std", "_ci_low", "_ci_high")],
              [[name, e["runs"]] + [("" if e[m][k] is None else f"{e[m][k]:.5f}") for m in METRICS for k in ("mean", "std", "ci_low", "ci_high")]
               for name, e in summary["systems"].items()])
    write_csv(out_dir / "per_class.csv", ["system", "label", "precision", "recall", "f1", "support"],
              [[name, lab] + [f"{v[k]:.5f}" for k in ("precision", "recall", "f1")] + [int(v["support"])]
               for name, e in summary["systems"].items() for lab, v in e["per_class"].items()])

    summary["differences"] = []
    for a, b in COMPARISONS:
        if a in draws and b in draws:
            d = draws[a] - draws[b]
            low, high = np.percentile(d, [2.5, 97.5], axis=0)
            for i, m in enumerate(METRICS):
                point = summary["systems"][a][m]["mean"] - summary["systems"][b][m]["mean"]
                summary["differences"].append({"system": a, "minus": b, "metric": m, "difference": point,
                                               "ci_low": float(low[i]), "ci_high": float(high[i])})
    write_csv(out_dir / "differences.csv", ["system", "minus", "metric", "difference", "ci_low", "ci_high"],
              [[d["system"], d["minus"], d["metric"]] + [f"{d[k]:.5f}" for k in ("difference", "ci_low", "ci_high")] for d in summary["differences"]])

    # Word-level analysis: error types and accuracy per group of words.
    gold_words, word_groups = [], []
    for g, record in zip(gold, test):
        words = canonical(g, script).split()
        entries = [w for w in record["words"] if w["units"]]
        assert len(words) == len(entries)
        gold_words.append(words)
        word_groups.append([slices_of(e, w != strip_accents(w, script), forms.get(strip_accents(w, script)), i,
                                      int(record["stanza"].split(".")[0]), script) for i, (w, e) in enumerate(zip(words, entries))])
    summary["errors"], summary["groups"], sizes, accuracy = {}, {}, Counter(), {}
    for groups in word_groups:
        for g in groups:
            sizes.update(g)
    for system in ANALYSED:
        if system not in preds:
            continue
        errors, hits, per_verse = Counter(), Counter(), Counter()
        for lines in preds[system]:
            for words, groups, line in zip(gold_words, word_groups, lines):
                before = errors["correct"]
                for w, group, p in zip(words, groups, align_words(words, canonical(line, script).split())):
                    kind = error_type(w, p, script)
                    errors[kind] += 1
                    if kind == "correct":
                        hits.update(group)
                per_verse[len(words) - errors["correct"] + before] += 1
        n = len(preds[system])
        summary["errors"][system] = {k: errors[k] / n for k in ("correct",) + ERROR_TYPES}
        summary.setdefault("wrong_words_per_verse", {})[system] = {k: v / n for k, v in sorted(per_verse.items())}
        accuracy[system] = {g: hits[g] / n / sizes[g] for g in sizes}
    write_csv(out_dir / "error_types.csv", ["system", "type", "words"],
              [[s, k, f"{v:.1f}"] for s, e in summary["errors"].items() for k, v in e.items()])
    write_csv(out_dir / "word_groups.csv", ["group", "value", "words"] + [f"word_accuracy: {s}" for s in accuracy],
              [[g, v, sizes[(g, v)]] + [f"{accuracy[s][(g, v)]:.5f}" for s in accuracy] for g, v in sorted(sizes)])
    summary["groups"] = [{"group": g, "value": v, "words": sizes[(g, v)], "accuracy": {s: accuracy[s][(g, v)] for s in accuracy}}
                         for g, v in sorted(sizes)]
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"{script}: {len(summary['systems'])} systems written to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
