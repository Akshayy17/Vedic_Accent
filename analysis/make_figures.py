#!/usr/bin/env python3
"""Draw the result charts in figures/ from the files in results/ and data/.

Usage: python analysis/make_figures.py [--fonts FOLDER_WITH_NOTO_SANS]
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, ticker  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vedic_accent.data import SPLITS, load_split  # noqa: E402

OUT = ROOT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
DARK, LIGHT = "#1757ac", "#84b9f3"     # the two scripts
COLOR = {"Word lookup": GRAY, "BiLSTM": BLUE, "BiLSTM + Grammar": ORANGE, "ByT5-Sanskrit": AQUA}
SCRIPT_NAME = {"iast": "Roman (IAST)", "deva": "Devanagari"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "xtick.major.size": 0,
        "ytick.major.size": 0,
    })


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print(f"figures/{name}.png")


def legend_above(target, handles, ncol, y=1.0):
    target.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=1.1,
                  handleheight=1.0, columnspacing=1.6)


def label_shares(_):
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 2.5))
    colors = {"none": "#cfcfcf", "acute": "#d63638", "grave": "#6a4ce2", "anudātta": BLUE, "svarita": "#6a4ce2"}
    for ax, script in zip(axes, ("iast", "deva")):
        counts = Counter(lab for s in SPLITS for r in load_split(script, s) for w in r["words"] for lab in w["labels"])
        total, left = sum(counts.values()), 0
        for lab in [x for x in colors if x in counts]:
            share = 100 * counts[lab] / total
            ax.barh(0, share, left=left, color=colors[lab], height=0.5, edgecolor="white", linewidth=1.5)
            if share > 5:
                ax.text(left + share / 2, 0, f"{share:.1f}%", ha="center", va="center",
                        color=INK if lab == "none" else "white", fontsize=10)
            left += share
        ax.set_xlim(0, 100)
        ax.set_yticks([0], [SCRIPT_NAME[script]])
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_xticks([])
        handles = [Patch(color=colors[x], label=f"{x} ({counts[x]:,})") for x in colors if x in counts]
        legend_above(ax, handles, 3, 0.88)
    fig.subplots_adjust(hspace=0.55)
    save(fig, "data_label_shares")


def hymn_split(_):
    where = {r["stanza"].rsplit(".", 1)[0]: i for i, s in enumerate(SPLITS) for r in load_split("iast", s)}
    books = defaultdict(list)
    for hymn in sorted(where):
        books[int(hymn.split(".")[0])].append(where[hymn])
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    longest = max(map(len, books.values()))
    colors = ["#cfe0f3", ORANGE, "#1757ac"]
    grid = [[books[b][i] if i < len(books[b]) else float("nan") for i in range(longest)] for b in sorted(books)]
    ax.pcolormesh(range(1, longest + 2), range(1, 12), grid, cmap=ListedColormap(colors), vmin=-0.5, vmax=2.5,
                  edgecolors="white", linewidth=0.5)
    ax.invert_yaxis()
    ax.set_yticks([b + 0.5 for b in sorted(books)], sorted(books))
    ax.set_xlabel("Hymn")
    ax.set_ylabel("Book")
    ax.spines[["left", "bottom"]].set_visible(False)
    n = Counter(where.values())
    legend_above(ax, [Patch(color=colors[i], label=f"{s} ({n[i]} hymns)") for i, s in enumerate(SPLITS)], 3)
    save(fig, "data_hymn_split")


def training_curves(_):
    with open(ROOT / "results/training_history.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.2))
    panels = (("train_loss", "Training loss", 1), ("dev_word_accuracy", "Dev word accuracy (%)", 100), ("dev_macro_f1", "Dev Macro-F1", 1))
    for line, script in zip(axes, ("iast", "deva")):
        for ax, (key, label, scale) in zip(line, panels):
            for system in ("BiLSTM", "BiLSTM + Grammar"):
                for seed in ("17", "18", "19"):
                    sel = [r for r in rows if r["script"] == script and r["system"] == system and r["seed"] == seed]
                    ax.plot([int(r["epoch"]) for r in sel], [scale * float(r[key]) for r in sel], color=COLOR[system], lw=1.5, alpha=0.75)
            ax.set_xlabel(f"Epoch, {SCRIPT_NAME[script]}")
            ax.set_ylabel(label)
            ax.set_ylim(bottom=0)
            ax.set_xlim(1, 30)
            ax.set_xticks([1, 10, 20, 30])
            ax.grid(axis="y")
    legend_above(fig, [Patch(color=COLOR[s], label=s) for s in ("BiLSTM", "BiLSTM + Grammar")], 2, 0.9)
    fig.subplots_adjust(wspace=0.36, hspace=0.36)
    save(fig, "training_curves")


def main_comparison(res):
    order = ["Word lookup", "BiLSTM", "BiLSTM + Morphology", "BiLSTM + Grammar", "BiLSTM + Grammar + Head",
             "ByT5-Sanskrit LoRA", "ByT5-Sanskrit"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
    names = [s for s in order if s in res["iast"]["systems"]]
    for ax, script in zip(axes, ("iast", "deva")):
        for y, name in enumerate(names):
            e = res[script]["systems"].get(name)
            if e is None:
                ax.text(2, y, "not trained", va="center", color=MUTED, fontsize=9)
                continue
            m = e["word_accuracy"]
            color = COLOR["ByT5-Sanskrit"] if "ByT5" in name else GRAY if name == "Word lookup" else BLUE if name == "BiLSTM" else ORANGE
            ax.barh(y, 100 * m["mean"], color=color, height=0.56)
            ax.plot([100 * m["ci_low"], 100 * m["ci_high"]], [y, y], color=INK, lw=1.3)
            ax.text(100 * m["ci_high"] + 1.2, y, f"{100 * m['mean']:.1f}", va="center", fontsize=9.5)
        ax.set_xlim(0, 104)
        ax.set_xlabel(f"Word accuracy (%), {SCRIPT_NAME[script]}")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.subplots_adjust(wspace=0.06)
    save(fig, "results_main")


def ablation(res):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))
    for ax, script in zip(axes, ("iast", "deva")):
        s = res[script]["systems"]
        keys = ["BiLSTM"] + [k for k in s if k.startswith("Step")] + ["BiLSTM + Grammar"]
        names = {"upos": "part of speech", "deprel": "dependency label"}
        labels = ["letters"] + ["+ " + names.get(k.split("+ ")[1], k.split("+ ")[1]) for k in keys[1:-1]] + ["+ lemma"]
        values = [[100 * v for v in s[k]["word_accuracy"]["values"]] for k in keys]
        ax.plot(range(len(keys)), [sum(v) / len(v) for v in values], color=ORANGE, lw=2, zorder=2)
        for x, v in enumerate(values):
            ax.scatter([x] * len(v), v, s=20, color=ORANGE, alpha=0.55, linewidth=0, zorder=3)
        for x in (0, 1, len(keys) - 2, len(keys) - 1):
            mean = sum(values[x]) / len(values[x])
            left = x in (len(keys) - 1, 1)
            ax.annotate(f"{mean:.1f}", (x, mean), textcoords="offset points", xytext=(-6 if left else 5, 7 if left else -14),
                        ha="right" if left else "left", fontsize=9.5)
        ax.set_xticks(range(len(keys)), labels, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_ylabel(f"Word accuracy (%), {SCRIPT_NAME[script]}")
        ax.grid(axis="y")
        low = min(min(v) for v in values)
        ax.set_ylim(low - 2.5, max(max(v) for v in values) + 2)
    fig.subplots_adjust(wspace=0.24)
    save(fig, "results_ablation")


def differences(res):
    pairs = [("BiLSTM + Morphology", "BiLSTM", "+ morphology"), ("BiLSTM + Grammar", "BiLSTM + Morphology", "+ dependency label"),
             ("BiLSTM + Grammar + Head", "BiLSTM + Grammar", "+ head attention")]
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    for i, (a, b, _) in enumerate(pairs):
        for script, dy, color in (("iast", -0.14, DARK), ("deva", 0.14, LIGHT)):
            d = next(x for x in res[script]["differences"] if x["system"] == a and x["minus"] == b and x["metric"] == "word_accuracy")
            ax.plot([100 * d["ci_low"], 100 * d["ci_high"]], [i + dy] * 2, color=color, lw=2)
            ax.scatter(100 * d["difference"], i + dy, s=42, color=color, zorder=3, edgecolor="white", linewidth=1.2)
            ax.text(100 * d["ci_high"] + 0.2, i + dy, f"{100 * d['difference']:+.2f}", va="center", fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(3), [p[2] for p in pairs])
    ax.invert_yaxis()
    ax.set_xlim(-0.8, 12.4)
    ax.set_xlabel("Change in word accuracy (percentage points)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    legend_above(ax, [Patch(color=DARK, label=SCRIPT_NAME["iast"]), Patch(color=LIGHT, label=SCRIPT_NAME["deva"])], 2)
    save(fig, "results_morphology_vs_syntax")


def confusion(res):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))
    for row, script in zip(axes, ("iast", "deva")):
        for ax, system in zip(row, ("BiLSTM + Grammar", "ByT5-Sanskrit")):
            e = res[script]["systems"][system]
            labels, c = list(e["per_class"]), e["confusion"]
            share = [[100 * v / sum(r) for v in r] for r in c]
            ax.imshow(share, cmap=BLUES, vmin=0, vmax=100)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{share[i][j]:.1f}%\n{c[i][j]:,.0f}", ha="center", va="center", fontsize=9,
                            color="white" if share[i][j] > 55 else INK)
            ax.set_xticks(range(3), labels)
            ax.set_yticks(range(3), labels)
            ax.set_xlabel(f"Predicted, {system}")
            ax.set_ylabel(f"Edition, {SCRIPT_NAME[script]}")
            ax.spines[:].set_visible(False)
    fig.subplots_adjust(wspace=0.5, hspace=0.34)
    save(fig, "results_confusion")


def grouped(res, script, rows, name, height):
    """Dot plot: word accuracy of the four analysed systems for groups of words."""
    data = {(g["group"], g["value"]): g for g in res[script]["groups"]}
    fig, ax = plt.subplots(figsize=(7.8, height))
    for y, (key, label) in enumerate(rows):
        g = data[key]
        values = {s: 100 * v for s, v in g["accuracy"].items()}
        ax.axhspan(y - 0.4, y + 0.4, color="#f7f7f5", zorder=0)
        for s, v, dy in zip(values, values.values(), (-0.27, -0.09, 0.09, 0.27)):
            ax.scatter(v, y + dy, s=50, color=COLOR[s], zorder=3, edgecolor="white", linewidth=1.2)
    ax.set_yticks(range(len(rows)), [f"{label} ({data[key]['words']:,})" for key, label in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Word accuracy (%)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    legend_above(ax, [Patch(color=c, label=s) for s, c in COLOR.items()], 4)
    save(fig, name)


def groups(res):
    grouped(res, "iast", [(("word form in training", v), label) for v, label in (
        ("seen, one accentuation", "Seen, one accentuation"), ("seen, several accentuations", "Seen, several accentuations"),
        ("never seen", "Never seen"))], "errors_seen_unseen", 2.6)
    grouped(res, "iast", [(("finite verb", "unaccented"), "Finite verb, unaccented"), (("finite verb", "accented"), "Finite verb, accented"),
                          (("vocative", "unaccented"), "Vocative, unaccented"), (("vocative", "accented"), "Vocative, accented"),
                          (("vocative position", "first word of verse"), "Vocative, first word of verse")], "errors_verbs_vocatives", 3.9)
    pos = [("NOUN", "Noun"), ("VERB", "Verb"), ("ADJ", "Adjective"), ("PRON", "Pronoun"), ("ADP", "Preposition / preverb"),
           ("PART", "Particle"), ("ADV", "Adverb"), ("CONJ", "Conjunction"), ("NUM", "Numeral")]
    grouped(res, "iast", [(("part of speech", p), label) for p, label in pos] + [(("part of speech", "no grammar found"), "No grammar found")],
            "errors_part_of_speech", 7.0)


def error_types(res):
    kinds = [("too many marks", "#0e3d7e"), ("mark on unmarked word", "#2370cd"), ("wrong place", "#84b9f3"), ("all marks missing", "#f2a600"),
             ("too few marks", "#f8d180"), ("wrong mark", "#b9b9b4")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.3), sharey=True)
    systems = ["BiLSTM", "BiLSTM + Grammar", "ByT5-Sanskrit"]
    for ax, script in zip(axes, ("iast", "deva")):
        for y, s in enumerate(systems):
            left = 0
            for kind, color in kinds:
                n = res[script]["errors"][s][kind] + (res[script]["errors"][s]["letters changed"] if kind == "wrong mark" else 0)
                ax.barh(y, n, left=left, color=color, height=0.52, edgecolor="white", linewidth=1)
                left += n
            ax.text(left * 1.01 + 30, y, f"{left:,.0f}", va="center", fontsize=9.5)
        ax.set_xlabel(f"Wrong words, {SCRIPT_NAME[script]}")
        ax.set_xlim(0, 10900)
        ax.set_xticks(range(0, 10001, 2500))
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    axes[0].set_yticks(range(3), systems)
    axes[0].invert_yaxis()
    names = {"wrong mark": "wrong mark or letter changed"}
    legend_above(fig, [Patch(color=c, label=names.get(k, k)) for k, c in kinds], 3, 0.92)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "errors_types")


def grammar_removed(res):
    rows = [("BiLSTM", "Trained without grammar", BLUE), ("BiLSTM + Grammar", "Trained and tested with grammar", ORANGE),
            ("BiLSTM + Grammar, grammar removed at test time", "Trained with grammar, tested without", "#f9c3a5")]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 1.7), sharey=True)
    for ax, script in zip(axes, ("iast", "deva")):
        for y, (s, _, color) in enumerate(rows):
            v = 100 * res[script]["systems"][s]["word_accuracy"]["mean"]
            ax.barh(y, v, color=color, height=0.55)
            ax.text(v + 1.2, y, f"{v:.1f}", va="center", fontsize=9.5)
        ax.set_xlim(0, 104)
        ax.set_xlabel(f"Word accuracy (%), {SCRIPT_NAME[script]}")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(3), [r[1] for r in rows])
    axes[0].invert_yaxis()
    fig.subplots_adjust(wspace=0.06)
    save(fig, "results_grammar_removed")


def per_script(height, width=9.4, **kw):
    fig, axes = plt.subplots(1, 2, figsize=(width, height), **kw)
    return fig, dict(zip(("iast", "deva"), axes))


def verse_lengths(_):
    fig, axes = per_script(2.8)
    for script, ax in axes.items():
        n = Counter(sum(bool(w["units"]) for w in r["words"]) for s in SPLITS for r in load_split(script, s))
        ax.bar(list(n), list(n.values()), color=DARK if script == "iast" else LIGHT, width=0.8)
        ax.set_xlabel(f"Words in a verse, {SCRIPT_NAME[script]}")
        ax.set_ylabel("Verses")
        ax.grid(axis="y")
    fig.subplots_adjust(wspace=0.26)
    save(fig, "data_verse_lengths")


def alignment_quality(_):
    fig, ax = plt.subplots(figsize=(8.2, 1.7))
    parts = [("identical", DARK), ("similar", LIGHT), ("no grammar", "#d9d9d6")]
    for y, script in enumerate(("iast", "deva")):
        sims = [w["align_sim"] for s in SPLITS for r in load_split(script, s) for w in r["words"] if w["units"]]
        shares = [sum(x == 1 for x in sims), sum(0 < x < 1 for x in sims), sum(x == 0 for x in sims)]
        left = 0
        for (_, color), n in zip(parts, shares):
            v = 100 * n / len(sims)
            ax.barh(y, v, left=left, color=color, height=0.55, edgecolor="white", linewidth=1.5)
            if v > 5:
                ax.text(left + v / 2, y, f"{v:.1f}%", ha="center", va="center", color="white" if color == DARK else INK)
            else:
                ax.text(100.8, y, f"{v:.1f}%", va="center")
            left += v
    ax.set_yticks([0, 1], [SCRIPT_NAME["iast"], SCRIPT_NAME["deva"]])
    ax.invert_yaxis()
    ax.set_xlim(0, 106)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    legend_above(ax, [Patch(color=c, label=n) for n, c in parts], 3)
    save(fig, "data_alignment_quality")


FIELD_NAMES = {"lemma": "Lemma", "upos": "Part of speech", "number": "Number", "case": "Case", "gender": "Gender", "tense": "Tense",
               "mood": "Mood", "person": "Person", "deprel": "Dependency label", "head": "Head in the verse"}


def grammar_coverage(_):
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    with open(ROOT / "results/iast/annotation_coverage.csv", encoding="utf-8") as f:
        share = {r["field"]: 100 * float(r["share"]) for r in csv.DictReader(f) if r["split"] == "test"}
    for y, k in enumerate(FIELD_NAMES):
        ax.barh(y, share[k], color=ORANGE if k in ("deprel", "head") else BLUE, height=0.6)
        ax.text(share[k] + 1, y, f"{share[k]:.1f}", va="center", fontsize=9.5)
    ax.set_yticks(range(len(FIELD_NAMES)), list(FIELD_NAMES.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 106)
    ax.set_xlabel("Test words with a value (%)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    legend_above(ax, [Patch(color=BLUE, label="word itself"), Patch(color=ORANGE, label="sentence structure")], 2)
    save(fig, "data_grammar_coverage")


def accent_position(_):
    """Where the acute falls in words with exactly one acute."""
    from analysis.build_results import VOWELS, syllable_count
    marks, table = Counter(), defaultdict(Counter)
    for s in SPLITS:
        for r in load_split("iast", s):
            for w in r["words"]:
                n = syllable_count(w["units"], "iast")
                k = sum(lab != "none" for lab in w["labels"])
                if n:
                    marks[min(k, 3)] += 1
                if w["labels"].count("acute") == 1 and k == 1:
                    i = w["labels"].index("acute")
                    if w["units"][i] in VOWELS and 2 <= n <= 6:
                        table[n][min(syllable_count(w["units"][:i + 1], "iast"), n)] += 1
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1), gridspec_kw={"width_ratios": [1, 1.5]})
    total = sum(marks.values())
    for k in range(4):
        v = 100 * marks[k] / total
        axes[0].bar(k, v, color=DARK, width=0.6)
        axes[0].text(k, v + 1.2, f"{v:.1f}", ha="center", fontsize=9.5)
    axes[0].set_xticks(range(4), ["0", "1", "2", "3+"])
    axes[0].set_xlabel("Marks on a word")
    axes[0].set_ylabel("Words (%)")
    axes[0].set_ylim(0, 85)
    axes[0].grid(axis="y")
    grid = [[100 * table[n][i] / sum(table[n].values()) if i <= n else float("nan") for i in range(1, 7)] for n in range(2, 7)]
    axes[1].imshow(grid, cmap=BLUES, vmin=0, vmax=75, aspect="auto")
    for y, row in enumerate(grid):
        for x, v in enumerate(row):
            if v == v:
                axes[1].text(x, y, f"{v:.0f}%", ha="center", va="center", color="white" if v > 38 else INK, fontsize=9.5)
    axes[1].set_xticks(range(6), [str(i) for i in range(1, 7)])
    axes[1].set_yticks(range(5), [str(i) for i in range(2, 7)])
    axes[1].set_xlabel("Accented syllable")
    axes[1].set_ylabel("Syllables in the word")
    axes[1].spines[:].set_visible(False)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "data_accent_position")


def word_forms(res):
    kinds = [("seen, one accentuation", "seen, always the same accent", DARK), ("seen, several accentuations", "seen, different accents", LIGHT),
             ("never seen", "never seen", ORANGE)]
    fig, ax = plt.subplots(figsize=(8.2, 1.7))
    for y, script in enumerate(("iast", "deva")):
        n = {g["value"]: g["words"] for g in res[script]["groups"] if g["group"] == "word form in training"}
        left = 0
        for k, _, color in kinds:
            v = 100 * n[k] / sum(n.values())
            ax.barh(y, v, left=left, color=color, height=0.55, edgecolor="white", linewidth=1.5)
            ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center", color=INK if color == LIGHT else "white")
            left += v
    ax.set_yticks([0, 1], [SCRIPT_NAME["iast"], SCRIPT_NAME["deva"]])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    legend_above(ax, [Patch(color=c, label=t) for _, t, c in kinds], 3)
    save(fig, "data_seen_words")


MAIN = ("BiLSTM", "BiLSTM + Morphology", "BiLSTM + Grammar", "BiLSTM + Grammar + Head", "ByT5-Sanskrit LoRA", "ByT5-Sanskrit")


def system_color(name):
    return AQUA if "ByT5" in name else BLUE if name == "BiLSTM" else ORANGE


def all_scores(res):
    panels = [("macro_f1", "Macro-F1", 1), ("unit_accuracy", None, 100), ("word_accuracy", "Word accuracy (%)", 100),
              ("wer_words", "WER per word", 1), ("cer", "CER", 1), ("der", "DER", 1)]
    for script in ("iast", "deva"):
        fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.0), sharey=True)
        for ax, (m, title, scale) in zip(axes.flat, panels):
            values = [scale * res[script]["systems"][s][m]["mean"] for s in MAIN]
            top = 100 if scale == 100 else 1 if m == "macro_f1" else max(values)
            for y, (s, v) in enumerate(zip(MAIN, values)):
                ax.barh(y, v, color=system_color(s), height=0.6)
                ax.text(v + top * 0.02, y, f"{v:.1f}" if scale == 100 else f"{v:.3f}", va="center", fontsize=9)
            ax.set_xlim(0, top * 1.2)
            ax.set_xlabel(title or ("Letter accuracy (%)" if script == "iast" else "Syllable accuracy (%)"))
            ax.grid(axis="x")
            ax.spines["left"].set_visible(False)
        axes[0][0].set_yticks(range(len(MAIN)), MAIN)
        axes[0][0].invert_yaxis()
        fig.subplots_adjust(wspace=0.1, hspace=0.38)
        save(fig, f"results_all_scores_{script}")


def bootstrap(res):
    fig, axes = per_script(2.9)
    for script, ax in axes.items():
        for s in COLOR:
            h = res[script]["systems"][s]["bootstrap_word_accuracy"]
            ax.bar([float(k) + 0.05 for k in h], [100 * v / 10000 for v in h.values()], width=0.1, color=COLOR[s], alpha=0.85)
        ax.set_xlabel(f"Word accuracy (%), {SCRIPT_NAME[script]}")
        ax.set_ylabel("Share of draws (%)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
    legend_above(fig, [Patch(color=c, label=s) for s, c in COLOR.items()], 4, 0.92)
    fig.subplots_adjust(wspace=0.24)
    save(fig, "results_bootstrap")


def label_scores(res):
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.0), sharey=True)
    systems = ("BiLSTM", "BiLSTM + Grammar", "ByT5-Sanskrit")
    for row, script in zip(axes, ("iast", "deva")):
        for ax, lab in zip(row, res[script]["systems"]["BiLSTM"]["per_class"]):
            for i, s in enumerate(systems):
                v = res[script]["systems"][s]["per_class"][lab]
                for x, k in enumerate(("precision", "recall", "f1")):
                    ax.bar(x + (i - 1) * 0.27, v[k], width=0.24, color=COLOR[s])
                    ax.text(x + (i - 1) * 0.27, v[k] + 0.015, f"{v[k]:.2f}"[1:] if v[k] < 0.995 else "1.0", ha="center", fontsize=8)
            ax.set_xticks(range(3), ["Precision", "Recall", "F1"])
            ax.set_xlabel(f"{lab}, {SCRIPT_NAME[script]}")
            ax.set_ylim(0, 1.09)
            ax.grid(axis="y")
    legend_above(fig, [Patch(color=COLOR[s], label=s) for s in systems], 3, 0.9)
    fig.subplots_adjust(wspace=0.08, hspace=0.42)
    save(fig, "results_labels")


def step_gains(res):
    fig, axes = per_script(3.3, sharey=True)
    for script, ax in axes.items():
        s = res[script]["systems"]
        keys = ["BiLSTM"] + [k for k in s if k.startswith("Step")] + ["BiLSTM + Grammar"]
        names = ["case", "part of speech", "dependency label", "tense", "person", "gender", "number", "mood", "lemma"]
        acc = [100 * s[k]["word_accuracy"]["mean"] for k in keys]
        for y, name in enumerate(names):
            v = acc[y + 1] - acc[y]
            ax.barh(y, v, color=ORANGE if v > 0 else "#b9b9b4", height=0.6)
            ax.text(max(v, 0) + 0.12, y, f"{v:+.2f}", va="center", fontsize=9.5)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(9), names)
        ax.set_xlim(-0.9, 7.4)
        ax.set_xlabel(f"Change in word accuracy (points), {SCRIPT_NAME[script]}")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    axes["iast"].invert_yaxis()
    fig.subplots_adjust(wspace=0.06)
    save(fig, "results_step_gains")


def syntax_where_annotated(_):
    fig, ax = plt.subplots(figsize=(7.8, 2.3))
    for script, dy, color in (("iast", -0.14, DARK), ("deva", 0.14, LIGHT)):
        with open(ROOT / f"results/{script}/syntax_subset.csv", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["system"] == "BiLSTM + Grammar" and r["minus"]]
        for y, r in enumerate(rows):
            v, low, high = (100 * float(r[k]) for k in ("word_accuracy_or_difference", "ci_low", "ci_high"))
            ax.plot([low, high], [y + dy] * 2, color=color, lw=2)
            ax.scatter(v, y + dy, s=42, color=color, zorder=3, edgecolor="white", linewidth=1.2)
            ax.text(high + 0.04, y + dy, f"{v:+.2f}", va="center", fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks([0, 1], ["Words with a label", "Words without a label"])
    ax.set_ylim(1.5, -0.5)
    ax.set_xlabel("Change in word accuracy by the dependency label (points)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    legend_above(ax, [Patch(color=DARK, label=SCRIPT_NAME["iast"]), Patch(color=LIGHT, label=SCRIPT_NAME["deva"])], 2)
    save(fig, "results_syntax_where_annotated")


def syllables(res):
    fig, axes = per_script(3.1, sharey=True)
    for script, ax in axes.items():
        g = sorted((x for x in res[script]["groups"] if x["group"] == "syllables" and x["value"] != "0" and x["words"] >= 100), key=lambda x: x["value"])
        for s, c in COLOR.items():
            ax.plot(range(len(g)), [100 * x["accuracy"][s] for x in g], color=c, lw=2, marker="o", ms=5)
        ax.set_xticks(range(len(g)), [x["value"].replace(" or more", "+") for x in g])
        ax.set_xlabel(f"Syllables in the word, {SCRIPT_NAME[script]}")
        ax.set_ylim(0, 102)
        ax.grid(axis="y")
    axes["iast"].set_ylabel("Word accuracy (%)")
    legend_above(fig, [Patch(color=c, label=s) for s, c in COLOR.items()], 4, 0.92)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "errors_word_length")


def books(res):
    fig, axes = per_script(3.1, sharey=True)
    for script, ax in axes.items():
        g = sorted((x for x in res[script]["groups"] if x["group"] == "book"), key=lambda x: x["value"])
        for s, c in COLOR.items():
            ax.plot(range(1, 11), [100 * x["accuracy"][s] for x in g], color=c, lw=2, marker="o", ms=5)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel(f"Book, {SCRIPT_NAME[script]}")
        ax.set_ylim(0, 102)
        ax.grid(axis="y")
    axes["iast"].set_ylabel("Word accuracy (%)")
    legend_above(fig, [Patch(color=c, label=s) for s, c in COLOR.items()], 4, 0.92)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "errors_books")


def wrong_per_verse(res):
    fig, axes = per_script(3.0, sharey=True)
    systems = ("BiLSTM", "BiLSTM + Grammar", "ByT5-Sanskrit")
    for script, ax in axes.items():
        for i, s in enumerate(systems):
            n = Counter()
            for k, v in res[script]["wrong_words_per_verse"][s].items():
                n[min(int(k), 8)] += 100 * v / res[script]["test_verses"]
            ax.bar([k + (i - 1) * 0.28 for k in range(9)], [n[k] for k in range(9)], width=0.26, color=COLOR[s])
        ax.set_xticks(range(9), [str(k) for k in range(8)] + ["8+"])
        ax.set_xlabel(f"Wrong words in a verse, {SCRIPT_NAME[script]}")
        ax.grid(axis="y")
    axes["iast"].set_ylabel("Verses (%)")
    legend_above(fig, [Patch(color=COLOR[s], label=s) for s in systems], 3, 0.92)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "errors_per_verse")


def earlier_work(res):
    """Published error rates of Rajeev P and Kulkarni (2025), Table 2, next to ours (different test data)."""
    published = {"BiLSTM-CRF": (0.2367, 0.0448, 0.3197), "ByT5 LoRA": (0.3614, 0.1042, 0.1598), "ByT5 full": (0.1023, 0.0246, 0.0685)}
    rows = [(k, v, "#b9b9b4") for k, v in published.items()]
    for s in ("BiLSTM + Grammar", "ByT5-Sanskrit"):
        e = res["deva"]["systems"][s]
        rows.append((s, tuple(e[m]["mean"] for m in ("wer_words", "cer", "der")), COLOR[s]))
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.3), sharey=True)
    for i, (ax, name) in enumerate(zip(axes, ("WER per word", "CER", "DER"))):
        top = max(r[1][i] for r in rows)
        for y, (_, v, c) in enumerate(rows):
            ax.barh(y, v[i], color=c, height=0.6)
            ax.text(v[i] + top * 0.02, y, f"{v[i]:.3f}", va="center", fontsize=9)
        ax.set_xlim(0, top * 1.22)
        ax.set_xlabel(name)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(5), [r[0] for r in rows])
    axes[0].invert_yaxis()
    legend_above(fig, [Patch(color="#b9b9b4", label="published, their test data"), Patch(color=ORANGE, label="our BiLSTM + Grammar"), Patch(color=AQUA, label="our ByT5-Sanskrit")], 3, 0.92)
    fig.subplots_adjust(wspace=0.1)
    save(fig, "earlier_work")


def label_weights(_):
    """Weight of a mistake on each label in training (inverse frequency)."""
    from vedic_accent.data import class_weights
    from vedic_accent.text import LABELS
    fig, axes = per_script(2.1)
    for script, ax in axes.items():
        w = class_weights(load_split(script, "train"), script)
        for y, (lab, v) in enumerate(zip(LABELS[script], w)):
            ax.barh(y, v, color=["#cfcfcf", "#d63638" if script == "iast" else BLUE, "#6a4ce2"][y], height=0.6)
            ax.text(v * 1.02 + max(w) * 0.01, y, f"{v:.2f}", va="center")
        ax.set_yticks(range(3), LABELS[script])
        ax.invert_yaxis()
        ax.set_xlim(0, max(w) * 1.17)
        ax.set_xlabel(f"Weight of a mistake, {SCRIPT_NAME[script]}")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "training_label_weights")


FIGURES = [label_shares, hymn_split, training_curves, main_comparison, ablation, differences, confusion, groups, error_types, grammar_removed,
           verse_lengths, alignment_quality, grammar_coverage, accent_position, word_forms, all_scores, bootstrap, label_scores, step_gains,
           syntax_where_annotated, syllables, books, wrong_per_verse, earlier_work, label_weights]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="names of drawing functions")
    parser.add_argument("--fonts", help="folder with NotoSans-*.ttf (default: the matplotlib font)")
    args = parser.parse_args()
    style()
    if args.fonts:
        for path in Path(args.fonts).glob("NotoSans-*.ttf"):
            font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"] = "Noto Sans"
    OUT.mkdir(exist_ok=True)
    results = {s: json.loads((ROOT / f"results/{s}/summary.json").read_text(encoding="utf-8")) for s in ("iast", "deva")}
    for draw in FIGURES:
        if args.only and draw.__name__ not in args.only:
            continue
        draw(results)


if __name__ == "__main__":
    main()
