#!/usr/bin/env python3
"""Draw the method diagrams in figures/ (HTML rendered with headless Chromium).

Needs: pip install playwright && playwright install chromium
Usage: python analysis/make_diagrams.py --fonts FOLDER   (NotoSans-*.ttf, NotoSansDevanagari-*.ttf, NotoSansMono-Regular.ttf)
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from vedic_accent.data import load_split  # noqa: E402
from vedic_accent.metrics import score_text  # noqa: E402
from vedic_accent.predictor import BiLSTMPredictor  # noqa: E402
from vedic_accent.text import canonical, split_units  # noqa: E402

HIGH, LOW, FALL, REST = "#d63638", "#257de0", "#6a4ce2", "#8a8a8a"
ORANGE, AQUA = "#f47230", "#00b894"

CSS = """
*{box-sizing:border-box;margin:0} body{background:#fff;font-family:'NS','ND',sans-serif;color:#191919;font-size:16px;line-height:1.35}
#fig{display:inline-block;padding:8px 14px;background:#fff}
.row{display:flex;align-items:center} .col{display:flex;flex-direction:column}
.box{border:1.4px solid #cfcfcf;border-radius:9px;padding:10px 14px;background:#fff;text-align:center}
.io{background:#f3f3f1;border-color:#dcdcd8} .a{background:#fdeee5;border-color:#f3b591} .b{background:#e3f6f1;border-color:#8fd3c4}
.c{background:#e8f1fc;border-color:#a9cbf3} .s{font-size:13px;color:#666} .m{font-family:'NM',monospace} b{font-weight:600}
.arr{color:#7a7a7a;font-size:22px;padding:0 9px;flex:none} .down{color:#7a7a7a;font-size:20px;text-align:center;line-height:1.25}
.hi{color:#d63638;font-weight:600} .lo{color:#257de0;font-weight:600} .fa{color:#6a4ce2;font-weight:600} .d{font-family:'ND';}
table{border-collapse:collapse} td,th{padding:5px 11px;text-align:center;font-weight:400}
"""


def box(text, cls="", style=""):
    return f'<div class="box {cls}" style="{style}">{text}</div>'


ARROW, DOWN = '<div class="arr">→</div>', '<div class="down">↓</div>'


def notation(_):
    """The word puróhitaṁ in both scripts with a schematic pitch line."""
    cols = [("pu", "पु॒", "anudātta", "low", LOW, 108), ("r<span class=hi>ó</span>", "रो", "udātta", "high", HIGH, 26),
            ("hi", "हि॑", "svarita", "falling", FALL, 0), ("taṁ", "तं", "unaccented", "level", REST, 78)]
    w = 170
    svg = [f'<svg width="{w * 4}" height="140">']
    svg += [f'<line x1="{w * i}" y1="0" x2="{w * i}" y2="140" stroke="#ececec"/>' for i in range(1, 4)]
    svg.append(f'<path d="M20 {108} H{w - 20}" stroke="{LOW}" stroke-width="5" stroke-linecap="round" fill="none"/>')
    svg.append(f'<path d="M{w + 20} 26 H{2 * w - 20}" stroke="{HIGH}" stroke-width="5" stroke-linecap="round" fill="none"/>')
    svg.append(f'<path d="M{2 * w + 20} 26 C{2 * w + 70} 26 {2 * w + 100} 78 {3 * w - 20} 78" stroke="{FALL}" stroke-width="5" stroke-linecap="round" fill="none"/>')
    svg.append(f'<path d="M{3 * w + 20} 78 H{4 * w - 20}" stroke="{REST}" stroke-width="5" stroke-linecap="round" fill="none"/></svg>')
    cell = "".join
    head = "text-align:right;color:#666;font-size:14px;padding-right:14px"
    return (f'<table><tr><td style="{head}">Pitch</td><td colspan=4 style="padding:0">{"".join(svg)}</td></tr>'
            f'<tr><td style="{head}">Tone</td>' + cell(f'<td style="width:{w}px;color:{c[4]}"><b>{c[2]}</b></td>' for c in cols) + "</tr>"
            f'<tr style="border-top:1px solid #e6e6e6"><td style="{head}">Roman</td>' + cell(f'<td style="font-size:28px">{c[0]}</td>' for c in cols) + "</tr>"
            f'<tr style="border-top:1px solid #e6e6e6"><td style="{head}">Devanagari</td>' + cell(f'<td class=d style="font-size:34px;line-height:1.7">{c[1]}</td>' for c in cols) + "</tr></table>")


def alignment(_):
    record = load_split("iast", "test")[0]
    words = [record["words"][i] for i in (1, 6, 7)]
    tokens = [("īḍe", 1), ("hotāram", 1), ("ratna", 0), ("dhātamam", 1)]
    x = [90, 290, 470, 640]
    wx = [90, 290, 555]
    svg = ['<svg width="760" height="250" style="font-family:NS">']

    def rect(cx, y, w, text, fill, stroke):
        svg.append(f'<rect x="{cx - w / 2}" y="{y}" width="{w}" height="40" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
                   f'<text x="{cx}" y="{y + 26}" text-anchor="middle" font-size="17" fill="#191919">{text}</text>')
    for i, w in enumerate(words):
        for j in ([i] if i < 2 else [2, 3]):
            svg.append(f'<path d="M{wx[i]} 52 L{x[j]} 128" stroke="#8a8a8a" stroke-width="1.8"/>')
        rect(wx[i], 12, 150 if i < 2 else 190, w["word_accented"], "#f3f3f1", "#cfcfcb")
        side = wx[i] + (12 if i < 2 else 0)
        svg.append(f'<text x="{side}" y="96" font-size="14" fill="#666" text-anchor="{"start" if i < 2 else "middle"}">{w["align_sim"]:.2f}</text>')
    for j, (t, last) in enumerate(tokens):
        rect(x[j], 128, 130, t, "#e8f1fc" if last else "#fff", "#a9cbf3" if last else "#cfcfcf")
    grammar = [("īḍ · VERB", "Pres · Ind · 1 · Sing"), ("hotṛ · NOUN", "Acc · Masc · Sing"), None, ("dhātama · ADJ", "Acc · Masc · Sing")]
    for j, g in enumerate(grammar):
        if g:
            svg.append(f'<path d="M{x[j]} 168 V188" stroke="#8a8a8a" stroke-width="1.8"/><text x="{x[j]}" y="208" text-anchor="middle" font-size="15">{g[0]}</text>'
                       f'<text x="{x[j]}" y="229" text-anchor="middle" font-size="13" fill="#666">{g[1]}</text>')
    label = '<div class="col s" style="width:96px;text-align:right;margin-right:12px;height:250px;justify-content:space-between;padding:20px 0 24px"><div>Edition</div><div style="margin-top:-6px">Corpus</div><div>Grammar</div></div>'
    return '<div class="row">' + label + "".join(svg) + "</svg></div>"


def dependencies(_):
    """Dependency tree of the first verse as arcs (heads and labels from the data)."""
    record = load_split("iast", "test")[0]
    words = record["words"]
    widths = [max(72, 11 * len(w["word_unaccented"]) + 22) for w in words]
    centers, left = [], 10
    for w in widths:
        centers.append(left + w / 2)
        left += w + 14
    base = 8 + int(0.75 * 42 * max(abs(i - w["head"] + 1) for i, w in enumerate(words) if w["head"])) + 14
    svg = [f'<svg width="{left}" height="{base + 62}" style="font-family:NS"><defs><marker id="t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0 0L10 5L0 10z" fill="#7a7a7a"/></marker></defs>']
    out_count = {}
    for i, w in enumerate(words):
        if w["head"]:
            h = w["head"] - 1
            k = out_count[h] = out_count.get(h, 0) + 1
            a, b = centers[h] + (7 * k if i > h else -7 * k), centers[i]
            top = base - 6 - 42 * abs(i - h)
            svg.append(f'<path d="M{a} {base} C{a} {top} {b} {top} {b} {base - 2}" fill="none" stroke="#9a9a9a" stroke-width="1.6" marker-end="url(#t)"/>')
            y = base - 0.75 * (base - top)
            svg.append(f'<rect x="{(a + b) / 2 - 4 * len(w["deprel"]) - 3}" y="{y - 9}" width="{8 * len(w["deprel"]) + 6}" height="17" fill="#fff"/>'
                       f'<text x="{(a + b) / 2}" y="{y + 4}" text-anchor="middle" font-size="13" fill="#1757ac">{w["deprel"]}</text>')
    for c, wd, w in zip(centers, widths, words):
        root = w["deprel"] == "root"
        svg.append(f'<rect x="{c - wd / 2}" y="{base}" width="{wd}" height="36" rx="8" fill="{"#fdeee5" if root else "#f3f3f1"}" stroke="{"#f3b591" if root else "#cfcfcb"}" stroke-width="1.4"/>'
                   f'<text x="{c}" y="{base + 24}" text-anchor="middle" font-size="17">{w["word_accented"]}</text>'
                   f'<text x="{c}" y="{base + 54}" text-anchor="middle" font-size="12.5" fill="#666">{w["upos"]}</text>')
    return "".join(svg) + "</svg>"


def word_vector(_):
    parts = [("Letters", "a g n i m", 96, "#cfe3fa"), ("Lemma", "agni", 64, "#fbd3bb"), ("Part of speech", "NOUN", 24, "#fbe3a6"),
             ("Morphology", "Acc · Masc · Sing", 48, "#c5ebe2"), ("Dependency", "obj", 24, "#dcd4f9")]
    scale = 3.3
    cells = "".join(f'<div style="width:{max(size * scale, 112)}px;text-align:center"><div class=s>{n}</div><div style="font-size:17px;margin:2px 0 6px">{v}</div>'
                    f'<div class=down>↓</div><div style="height:34px;background:{c};border-radius:5px;line-height:34px;font-weight:600">{size}</div></div>'
                    for n, v, size, c in parts)
    words = ["agnim", "īḷe", "purohitaṁ", "yajñasya", "…"]
    row = '<div class="arr" style="padding:0 4px">⇄</div>'.join(
        f'<div class="col" style="align-items:center"><div class="box {"a" if i == 0 else "io"}" style="width:138px">{w}<div class=s>{"256" if w != "…" else "&nbsp;"}</div></div>{DOWN}'
        f'<div class="box c" style="width:138px;padding:6px">context<div class=s>400</div></div></div>' for i, w in enumerate(words))
    return (f'<div class="col" style="align-items:flex-start"><div style="display:flex;gap:4px">{cells}</div><div class=down style="margin:4px 0;align-self:flex-start;margin-left:69px">↓</div>'
            f'<div class="row">{row}</div></div>')


def letter_step(context):
    word, probs = context
    marks = {"i": '<span class=hi>í</span>'}
    head = "text-align:right;color:#666;font-size:14px;padding-right:16px;white-space:nowrap"

    def line(name, cells, border=True):
        return f'<tr style="{"border-top:1px solid #e9e9e9" if border else ""}"><td style="{head}">{name}</td>' + "".join(f'<td style="width:112px">{c}</td>' for c in cells) + "</tr>"

    def chip(text, color):
        return f'<div style="background:{color};border-radius:6px;padding:5px 0">{text}</div>'
    n = len(word["units"])
    rows = line("Letter", [f'<span style="font-size:25px">{u}</span>' for u in word["units"]], False)
    rows += line("Letter vector", [chip("96", "#cfe3fa")] * n, False) + line("Position vector", [chip("16", "#fbe3a6")] * n, False)
    rows += line("Word context", [f'<div style="background:#e8f1fc;border:1.4px solid #a9cbf3;border-radius:6px;padding:4px 0">400</div>'] * n, False)
    rows += f'<tr><td style="{head}">BiLSTM over letters</td><td colspan={n}><div class="box a" style="padding:7px">← &nbsp; 128 + 128 &nbsp; →</div></td></tr>'
    for k, (label, color) in enumerate((("none", "191,191,191"), ("acute", "214,54,56"), ("grave", "106,76,226"))):
        rows += line(label, [f'<div style="background:rgba({color},{0.08 + 0.75 * p[k]:.2f});border-radius:6px;padding:5px 0;color:{"#fff" if p[k] > 0.6 and k else "#191919"}">{p[k]:.2f}</div>' for p in probs], k == 0)
    rows += line("Output", [f'<span style="font-size:25px">{marks.get(u, u)}</span>' for u in word["units"]])
    return f"<table>{rows}</table>"


def byt5(_):
    src, tgt = "agnim", "agním"
    head = "text-align:right;color:#666;font-size:14px;padding-right:16px;white-space:nowrap"

    def cells(text, accent):
        return "".join(f'<td colspan={len(c.encode())} style="font-size:23px;border-left:4px solid #fff;border-right:4px solid #fff;background:{"#fbdcdc" if c in accent else "#f3f3f1"}">{c}</td>' for c in text)

    def byte_cells(text, accent):
        return "".join(f'<td class=m style="width:74px;color:{HIGH if c in accent else "#191919"}">{b:02x}</td>' for c in text for b in c.encode())
    n = len(src.encode())
    pad = "<td></td>"
    return (f'<table><tr><td style="{head}">Input</td>{cells(src, "")}{pad}</tr><tr><td style="{head}">Bytes</td>{byte_cells(src, "")}{pad}</tr>'
            f'<tr><td></td><td colspan={n}>{DOWN}</td></tr>'
            f'<tr><td style="{head}">ByT5</td><td colspan={n}><div class="row" style="justify-content:center">{box("Encoder", "b", "width:170px")}{ARROW}{box("Decoder", "b", "width:210px")}</div></td></tr>'
            f'<tr><td></td><td colspan={n}>{DOWN}</td></tr>'
            f'<tr><td style="{head}">Bytes</td>{byte_cells(tgt, "í")}</tr><tr><td style="{head}">Output</td>{cells(tgt, "í")}</tr></table>')


def metrics(_):
    gold, pred = "agním īḷe puróhitaṁ yajñásya", "agním īḷé puróhitaṁ yajñasya"
    result = score_text([gold], [pred], "iast")
    ok = [g == p for g, p in zip(gold.split(), pred.split())]
    words, n_marks = len(ok), sum(lab != "none" for w in gold.split() for _, lab in split_units(w, "iast"))
    letters = sum(map(sum, result["confusion"]))

    def colour(text):
        return ["".join(f"<span class=hi>{u}\u0301</span>" if lab == "acute" else u for u, lab in split_units(w, "iast")) for w in text.split()]
    gold, pred = colour(gold), colour(pred)
    head = "text-align:right;color:#666;font-size:14px;padding-right:16px"

    def row(name, words, tint):
        return f'<tr><td style="{head}">{name}</td>' + "".join(
            f'<td style="font-size:21px;border:4px solid #fff;padding:8px 18px;background:{"#f3f3f1" if (o or not tint) else "#fbdcdc"}">{w}</td>' for w, o in zip(words, ok)) + "</tr>"
    marks = f'<tr><td style="{head}">Word</td>' + "".join(f"<td>{'✓' if o else '✗'}</td>" for o in ok) + "</tr>"
    cards = "".join(f'<div class="box" style="width:140px"><div class=s>{n}</div><div style="font-size:21px;font-weight:600">{v}</div></div>' for n, v in (
        ("Word accuracy", f"{result['word_accuracy'] * words:.0f} / {words}"), ("WER (words)", f"{result['wer'] * words:.0f} / {words}"),
        ("Letter accuracy", f"{result['unit_accuracy'] * letters:.0f} / {letters}"), ("DER", f"{result['der'] * n_marks:.0f} / {n_marks}")))
    return (f'<table style="margin:auto">{row("Edition", gold, 0)}{row("Predicted", pred, 1)}{marks}</table><div style="display:flex;gap:12px;margin-top:16px;justify-content:center">{cards}</div>')



def marked(word):
    """HTML of a word with its accented letters in colour."""
    out = []
    for unit, lab in split_units(word, "iast"):
        mark = {"none": "", "acute": "\u0301", "grave": "\u0300"}[lab]
        out.append(f'<span class="{"hi" if lab == "acute" else "fa"}">{unit}{mark}</span>' if mark else unit)
    return "".join(out)


def stages(_):
    items = [("1", "Sources", "2 editions<br>1 corpus", "io"), ("2", "Alignment", "word ↔ grammar", "a"), ("3", "Labels", "one per letter", "a"),
             ("4", "Split", "719 · 103 · 206<br>hymns", "a"), ("5", "Models", "BiLSTM<br>ByT5", "b"), ("6", "Scores", "words, letters,<br>marks", "c")]
    return '<div class="row">' + ARROW.join(
        f'<div class="box {c}" style="width:138px;height:112px"><div class=s>{n}</div><b>{t}</b><div class=s style="margin-top:4px">{d}</div></div>' for n, t, d, c in items) + "</div>"


def pipeline(_):
    def lane(items):
        return '<div class="row">' + ARROW.join(items) + "</div>"
    top = lane([box("Words + grammar<div class=s>agnim · NOUN · Acc</div>", "a", "width:190px"), box("<b>BiLSTM + Grammar</b><div class=s>2.6 M weights</div>", "a", "width:190px"),
                box("Label per letter<div class=s>– – – ´ –</div>", "a", "width:180px")])
    low = lane([box("Bytes<div class='s m'>61 67 6e 69 6d</div>", "b", "width:190px"), box("<b>ByT5-Sanskrit</b><div class=s>582 M weights</div>", "b", "width:190px"),
                box("Accented text<div class='s m'>61 67 6e c3 ad 6d</div>", "b", "width:180px")])
    return ('<div class="row">' + box("agnim īḷe purohitaṁ<div class='d' style='margin-top:4px'>अग्निमीळे पुरोहितं</div>", "io", "width:200px") + ARROW
            + f'<div class="col" style="gap:22px">{top}{low}</div>' + ARROW
            + box(f"{marked('agním')} īḷe {marked('puróhitaṁ')}<div class='d' style='margin-top:4px'>अ॒ग्निमी॑ळे पु॒रोहि॑तं</div>", "io", "width:200px") + "</div>")


def sentence_accents(_):
    """The same kind of word with and without accent (examples of the paper)."""
    rows = [("Vocative", "úpa tvā agne", 2, "inside the line", 0), ("Vocative", "ágne yáṁ yajñám adhvaráṁ", 0, "first in the line", 1),
            ("Verb", "sá íd devéṣu gachati", 3, "main clause", 0), ("Verb", "viśvátaḥ paribhū́r ási", 2, "subordinate clause", 1),
            ("Pronoun", "abhí tvā adhāṁ sáhīyasā", 1, "never accented", 0)]
    out = ""
    for i, (kind, text, k, place, accented) in enumerate(rows):
        words = "".join(f'<span style="padding:5px 11px;border-radius:7px;margin-right:4px;{"background:" + ("#fbdcdc" if accented else "#e4e4e1") if j == k else ""}">{marked(w)}</span>' for j, w in enumerate(text.split()))
        out += (f'<tr style="{"border-top:1px solid #e6e6e6" if i in (0, 2, 4) else ""}"><td style="text-align:right;color:#666">{kind if i in (0, 2, 4) else ""}</td>'
                f'<td style="text-align:left;font-size:20px;white-space:nowrap">{words}</td><td class=s style="text-align:left">{place}</td><td><b style="color:{HIGH if accented else REST}">{"accented" if accented else "unaccented"}</b></td></tr>')
    return f"<table>{out}</table>"


def sources(_):
    left = '<div class="col" style="gap:10px">' + "".join(box(t, "io", "width:300px") for t in (
        "<b>Aufrecht</b><div>agním īḷe puróhitaṁ</div>", "<b>Eichler</b><div class=d>अ॒ग्निमी॑ळे पु॒रोहि॑तं</div>", "<b>Digital Corpus of Sanskrit</b><div class=s>agnim · agni · NOUN · Acc · obj</div>")) + "</div>"
    split = '<div class="col" style="gap:7px">' + "".join(box(f"<b>{n}</b> <span class=s>{v} verses</span>", c, "width:170px;padding:7px 12px")
                                                               for n, v, c in (("train", "7,403", "c"), ("dev", "992", "a"), ("test", "2,157", "b"))) + "</div>"
    return ('<div class="row">' + left + ARROW + box("Align words", "", "width:125px") + ARROW + box("Accents<br>to labels", "", "width:125px") + ARROW
            + box("Split by hymn", "", "width:125px") + ARROW + split + "</div>")


def make_labels(_):
    record = load_split("iast", "test")[0]
    deva = load_split("deva", "test")[0]
    out = ""
    for word, script in ((record["words"][2], "iast"), (deva["words"][1], "deva")):
        font = "font-family:ND;font-size:27px" if script == "deva" else "font-size:25px"
        names = {"none": ("–", "#8a8a8a"), "acute": ("acute", HIGH), "anudātta": ("anudātta", LOW), "svarita": ("svarita", FALL)}
        n = len(word["units"])
        width = 58 if script == "iast" else 105
        from vedic_accent.text import join_units
        head = "text-align:right;color:#666;font-size:14px;padding-right:14px"
        out += f'<table style="margin-bottom:16px"><tr><td style="{head}">Edition</td>' + "".join(f'<td style="{font};width:{width}px">{join_units([u], [lab], script)}</td>' for u, lab in zip(word["units"], word["labels"]))
        out += f'</tr><tr style="background:#f3f3f1"><td style="{head}">Input</td>' + "".join(f'<td style="{font}">{u}</td>' for u in word["units"])
        out += f'</tr><tr><td style="{head}">Label</td>' + "".join(f'<td style="color:{names[lab][1]};font-weight:600;font-size:15px">{names[lab][0]}</td>' for lab in word["labels"]) + "</tr></table>"
        assert n == len(word["labels"])
    return out


def leakage(_):
    def verse(text, cls, mark=False):
        return f'<div class="box {cls}" style="padding:4px 10px;width:150px;font-size:13px;{"outline:3px solid #d63638" if mark else ""}">{text}</div>'
    def group(title, sides):
        cols = "".join(f'<div class="col" style="gap:6px;align-items:center"><div class=s>{n}</div>{"".join(v)}</div>' for n, v in sides)
        return f'<div class="col" style="align-items:center;gap:10px"><b>{title}</b><div style="display:flex;gap:18px;border:1.4px dashed #bdbdbd;border-radius:12px;padding:12px 16px">{cols}</div></div>'
    a = [verse("hymn A, verse 1", "io"), verse("hymn A, refrain", "io", True), verse("hymn B, verse 2", "c")]
    b = [verse("hymn A, refrain", "io", True), verse("hymn B, verse 1", "c")]
    c = [verse("hymn A, verse 1", "io"), verse("hymn A, refrain", "io"), verse("hymn A, refrain", "io")]
    d = [verse("hymn B, verse 1", "c"), verse("hymn B, verse 2", "c")]
    return '<div style="display:flex;gap:46px">' + group("Split by verse", (("train", a), ("test", b))) + group("Split by hymn", (("train", c), ("test", d))) + "</div>"


def letter_patterns(_):
    word = "agnim"
    rows = ""
    for k, color in ((2, "#cfe3fa"), (3, "#a9cbf3"), (4, "#84b9f3")):
        cells = "".join(f'<div style="background:{color};border-radius:6px;padding:6px 0;width:{k * 40}px;text-align:center;font-size:19px;letter-spacing:3px">{word[i:i + k]}</div>' for i in range(len(word) - k + 1))
        rows += f'<div class="row" style="gap:8px;margin:8px 0"><div class=s style="width:92px;text-align:right">{k} letters</div>{cells}<div class="arr">→</div>{box("strongest signal<div class=s>32</div>", "c", "padding:5px 12px")}</div>'
    return f'<div class="row"><div>{rows}</div>{ARROW}{box("word shape<div class=s>3 × 32 = 96</div>", "a", "width:150px")}</div>'


def reading(_):
    words = ["agnim", "īḷe", "purohitaṁ", "yajñasya", "devam", "r̥tvijam"]
    w = 142
    svg = [f'<svg width="{w * 6 + 90}" height="236" style="font-family:NS"><defs>' + "".join(
        f'<marker id="m{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>' for i, c in enumerate((ORANGE, LOW, "#8a8a8a"))) + "</defs>"]
    for i, t in enumerate(words):
        x = 90 + w * i
        svg.append(f'<rect x="{x}" y="4" width="112" height="36" rx="8" fill="#f3f3f1" stroke="#cfcfcb"/><text x="{x + 56}" y="28" text-anchor="middle" font-size="17">{t}</text>')
        for y, c, f in ((78, "#f3b591", "#fdeee5"), (132, "#a9cbf3", "#e8f1fc")):
            svg.append(f'<rect x="{x}" y="{y}" width="112" height="30" rx="8" fill="{f}" stroke="{c}"/><text x="{x + 56}" y="{y + 20}" text-anchor="middle" font-size="13">200</text>')
        svg.append(f'<rect x="{x}" y="194" width="112" height="34" rx="8" fill="#e3f6f1" stroke="#8fd3c4"/><text x="{x + 56}" y="216" text-anchor="middle" font-size="14">400</text>')
        svg.append(f'<path d="M{x + 56} 40 V74" stroke="#8a8a8a" stroke-width="1.6" marker-end="url(#m2)"/><path d="M{x + 56} 162 V190" stroke="#8a8a8a" stroke-width="1.6" marker-end="url(#m2)"/>')
        if i < 5:
            svg.append(f'<path d="M{x + 114} 93 H{x + w - 4}" stroke="{ORANGE}" stroke-width="2" marker-end="url(#m0)"/><path d="M{x + w - 2} 147 H{x + 118}" stroke="{LOW}" stroke-width="2" marker-end="url(#m1)"/>')
    for y, t in ((27, "Words"), (98, "Forward"), (152, "Backward"), (216, "Context")):
        svg.append(f'<text x="78" y="{y}" text-anchor="end" font-size="14" fill="#666">{t}</text>')
    return "".join(svg) + "</svg>"


def head_attention(_):
    return ('<div class="row">' + '<div class="col" style="gap:14px">' + box("agnim<div class=s>400</div>", "a", "width:130px") + box("īḷe (head)<div class=s>400</div>", "c", "width:130px") + "</div>" + ARROW
            + box("Gate<div class=s>0 … 1</div>", "", "width:110px") + ARROW + box("gate × īḷe<div class=s>400</div>", "c", "width:130px") + '<div class="arr">+</div>' + box("agnim<div class=s>400</div>", "a", "width:120px") + ARROW
            + box("Linear<div class=s>800 → 400</div>", "", "width:120px") + ARROW + box("agnim with head<div class=s>400</div>", "b", "width:160px") + "</div>")


def architecture(_):
    def feat(name, size, color, sub="&nbsp;"):
        return f'<div class="box" style="width:136px;background:{color};padding:8px 6px"><div>{name}</div><div class=s>{sub}</div><b>{size}</b></div>'
    feats = "".join([feat("Letters", 96, "#dcebfc", "agnim · CNN 2, 3, 4"), feat("Lemma", 64, "#fde2d2", "agni"), feat("Part of speech", 24, "#fcefc8", "NOUN"),
                     feat("Morphology", "6 × 8 = 48", "#d7f1ea", "Acc · Masc · Sing"), feat("Dependency", 24, "#e7e1fb", "obj")])
    wide = "width:740px;padding:9px"
    frame = "border:1.4px dashed #bdbdbd;border-radius:12px;padding:16px 18px;display:flex;flex-direction:column;align-items:center"
    first = (f'<div style="{frame}"><div style="display:flex;gap:15px">{feats}</div>{DOWN}{box("Word vector <b>256</b>", "io", wide)}{DOWN}'
             f'{box("BiLSTM over words · 2 layers · 200 per direction · <b>400</b>", "a", wide)}{DOWN}'
             f'<div class="box" style="{wide};border-style:dashed">Head attention (variant) · <b>400</b></div></div>')
    second = (f'<div style="{frame}"><div class="row" style="gap:12px">{box("Word context <b>400</b>", "c", "width:238px;padding:9px")}<span>+</span>{box("Letter <b>96</b>", "c", "width:215px;padding:9px")}<span>+</span>{box("Position <b>16</b>", "c", "width:215px;padding:9px")}</div>'
              f'{DOWN}{box("Linear 512 → <b>128</b>", "io", wide)}{DOWN}{box("BiLSTM over letters · 128 per direction · <b>256</b>", "a", wide)}{DOWN}'
              f'{box("Linear 256 → 128 → <b>3</b>", "io", wide)}{DOWN}{box("none · acute · grave", "b", wide)}</div>')

    def side(n, name):
        return f'<div style="writing-mode:vertical-rl;transform:rotate(180deg);text-align:center;color:#666;font-size:15px;margin-right:12px">Step {n}: {name}</div>'
    return (f'<div class="col" style="align-items:flex-end"><div class="row">{side(1, "words")}{first}</div>'
            f'<div class=down style="width:810px">↓</div><div class="row">{side(2, "letters")}{second}</div></div>')


def lora(_):
    def part(name, cls, items):
        return f'<div class="col" style="align-items:center;gap:10px"><b>{name}</b>{"".join(items)}</div>'
    big = "width:230px;height:118px;display:flex;align-items:center;justify-content:center;flex-direction:column"
    return ('<div style="display:flex;gap:70px">'
            + part("Full fine-tuning", "b", [box("582 M weights<div class=s>all trained</div>", "b", big)])
            + part("LoRA", "io", ['<div class="row" style="gap:12px">' + box("582 M weights<div class=s>fixed</div>", "io", big) + '<span style="font-size:22px">+</span>' + box("4.4 M<div class=s>trained</div>", "b", "width:92px;padding:10px 4px") + "</div>"]) + "</div>")


def lookup(_):
    rows = [("agnim", "agním", "in training"), ("deva", "deva", "in training, several accents"), ("abhrapruṣo", "abhrapruṣo", "not in training")]
    train = {}
    from collections import Counter
    from vedic_accent.text import strip_accents
    for r in load_split("iast", "train"):
        for w in canonical(r["text_accented"], "iast").split():
            train.setdefault(strip_accents(w, "iast"), Counter())[w] += 1
    out = ""
    for word, _, _ in rows:
        seen = train.get(word, Counter()).most_common(3)
        chips = "".join(f'<span class="box {"b" if i == 0 else "io"}" style="padding:5px 11px;margin-right:6px">{marked(w)} <span class=s>{n}×</span></span>' for i, (w, n) in enumerate(seen)) or '<span class="s">–</span>'
        out += f'<tr style="border-top:1px solid #e6e6e6"><td style="font-size:20px">{word}</td><td style="text-align:left">{chips}</td><td style="font-size:20px">{marked(seen[0][0]) if seen else word}</td></tr>'
    return f'<table><tr class=s><td>Word</td><td style="text-align:left">Found in training</td><td>Output</td></tr>{out}</table>'


def training_loop(_):
    return ('<div class="row">' + box("Verse<div class=s>32 at a time</div>", "io", "width:130px") + ARROW + box("Model", "a", "width:110px") + ARROW + box("Predicted labels", "", "width:130px") + ARROW
            + box("Compare with edition<div class=s>loss</div>", "c", "width:165px") + ARROW + box("Correct the weights", "a", "width:140px") + ARROW + box("Next verses", "io", "width:120px") + "</div>")


def verse_heat(_):
    """Probability of an accent on every letter, letters-only model and grammar model."""
    record = next(r for r in load_split("iast", "test") if r["stanza"] == "05.081.05")
    rows = []
    for name in ("bilstm_letters_iast", "bilstm_grammar_iast"):
        _, scores = BiLSTMPredictor(name, device="cpu").predict_records([record], return_scores=True)
        rows.append(scores[0])
    half = (len(record["words"]) + 1) // 2
    out = ""
    for part in (range(0, half), range(half, len(record["words"]))):
        out += '<table style="margin-bottom:14px">'
        for label, scores in (("Edition", None), ("BiLSTM", rows[0]), ("BiLSTM + Grammar", rows[1])):
            out += f'<tr><td class=s style="text-align:right;white-space:nowrap">{label}</td>'
            for m in part:
                word = record["words"][m]
                cells = ""
                for k, u in enumerate(word["units"]):
                    p = float(word["labels"][k] != "none") if scores is None else 1 - scores[m][k][0]
                    cells += f'<span style="display:inline-block;min-width:19px;padding:4px 2px;text-align:center;background:rgba(214,54,56,{p:.2f});color:{"#fff" if p > 0.55 else "#191919"}">{u}</span>'
                out += f'<td style="padding:4px 6px;white-space:nowrap;font-size:18px"><span style="border:1px solid #ddd;border-radius:5px;overflow:hidden;display:inline-block">{cells}</span></td>'
            out += "</tr>"
        out += "</table>"
    return out


def error_examples(_):
    """The first word of the test part for each type of mistake."""
    from analysis.build_results import align_words, error_type, read_lines
    test = load_split("iast", "test")
    out = f'<tr class=s><td></td><td>Edition</td><td>Predicted</td><td>Verse</td></tr>'
    for kind in ("wrong place", "too many marks", "too few marks", "mark on unmarked word", "all marks missing", "wrong mark", "letters changed"):
        name = "byt5_sanskrit_full" if kind == "letters changed" else "bilstm_grammar_seed17"
        lines = read_lines(ROOT / f"results/predictions/iast/{name}.txt.gz")
        pairs = ((g, p, r["stanza"]) for r, line in zip(test, lines) for g, p in zip(
            canonical(r["text_accented"], "iast").split(), align_words(canonical(r["text_accented"], "iast").split(), canonical(line, "iast").split()))
            if p and g != p and error_type(g, p, "iast") == kind)
        # A changed word is shown by the pair that differs least; the others may be shifted words.
        found = min(pairs, key=lambda x: Levenshtein.distance(x[0], x[1])) if kind == "letters changed" else next(pairs)
        out += (f'<tr style="border-top:1px solid #e6e6e6"><td style="text-align:right"><b>{kind}</b></td><td style="font-size:21px">{marked(found[0])}</td>'
                f'<td style="font-size:21px;background:#fdf1f1">{marked(found[1])}</td><td class=s>{".".join(str(int(x)) for x in found[2].split("."))}</td></tr>')
    return f"<table>{out}</table>"


def gallery(rule):
    def draw(_):
        data = json.loads((ROOT / "results/iast/examples.json").read_text(encoding="utf-8"))[rule]
        out = ""
        for e in data:
            out += f'<div style="margin-bottom:18px;max-width:1180px"><div class=s style="margin-bottom:4px">Verse {".".join(str(int(x)) for x in e["stanza"].split("."))}</div>'
            rows = [("Edition", [{"word": w, "result": None} for w in e["gold"]], "")] + [(s, w, e["wrong"][s]) for s, w in e["systems"].items()]
            for name, words, wrong in rows:
                chips = "".join(f'<span style="display:inline-block;padding:2px 7px;margin:2px;border-radius:5px;font-size:16.5px;background:{"#f3f3f1" if w["result"] is None else "#e3f6f1" if w["result"] == "correct" else "#f9cfcf"}">{marked(w["word"] or "–")}</span>' for w in words)
                out += (f'<div style="display:flex;border-top:1px solid #ececec;padding:3px 0"><div class=s style="width:138px;flex:none;text-align:right;padding:5px 12px 0 0">{name}</div>'
                        f'<div style="flex:1">{chips}</div><div style="width:42px;flex:none;text-align:center;padding-top:4px;font-weight:600;color:{HIGH if wrong else "#008a5e"}">{wrong}</div></div>')
            out += "</div>"
        return out
    return draw

FIGURES = {"background_accents": notation, "data_alignment": alignment, "data_dependencies": dependencies, "model_step1_words": word_vector,
           "model_step2_letters": letter_step, "model_byt5": byt5, "evaluation_metrics": metrics,
           "overview_stages": stages, "overview_pipeline": pipeline, "background_sentence": sentence_accents, "data_sources": sources,
           "data_labels": make_labels, "data_leakage": leakage, "model_letter_patterns": letter_patterns, "model_reading": reading,
           "model_head_attention": head_attention, "model_architecture": architecture, "model_lora": lora, "model_lookup": lookup,
           "training_loop": training_loop, "example_probabilities": verse_heat, "errors_examples": error_examples,
           "verses_grammar_helps": gallery("grammar_helps"), "verses_all_correct": gallery("all_correct"), "verses_byt5_only": gallery("byt5_only"),
           "verses_bilstm_only": gallery("bilstm_only"), "verses_all_fail": gallery("all_fail")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fonts", required=True)
    parser.add_argument("--only", nargs="*", choices=FIGURES)
    args = parser.parse_args()
    fonts = Path(args.fonts).resolve()
    faces = "".join(f"@font-face{{font-family:{n};src:url('{(fonts / f).as_uri()}');font-weight:{w}}}" for n, f, w in (
        ("NS", "NotoSans-Regular.ttf", 400), ("NS", "NotoSans-SemiBold.ttf", 600), ("ND", "NotoSansDevanagari-Regular.ttf", 400),
        ("NM", "NotoSansMono-Regular.ttf", 400)))

    record = load_split("iast", "test")[0]
    _, scores = BiLSTMPredictor("bilstm_grammar_iast", device="cpu").predict_records([record], return_scores=True)
    context = (record["words"][0], scores[0][0])

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 1200}, device_scale_factor=2)
        for name in args.only or FIGURES:
            path = Path(tmp) / f"{name}.html"
            path.write_text(f'<!doctype html><meta charset="utf-8"><style>{faces}{CSS}</style><div id="fig">{FIGURES[name](context)}</div>', encoding="utf-8")
            page.goto(path.as_uri())
            page.evaluate("document.fonts.ready")
            page.locator("#fig").screenshot(path=str(ROOT / "figures" / f"{name}.png"))
            print(f"figures/{name}.png")
        browser.close()


if __name__ == "__main__":
    main()
