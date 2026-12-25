#!/usr/bin/env python3
"""Draw the method diagrams in figures/ (HTML rendered with headless Chromium).

Needs: pip install playwright && playwright install chromium
Usage: python analysis/make_diagrams.py --fonts FOLDER   (NotoSans-*.ttf, NotoSansDevanagari-*.ttf, NotoSansMono-Regular.ttf)
"""
import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vedic_accent.data import load_split  # noqa: E402
from vedic_accent.metrics import score_text  # noqa: E402
from vedic_accent.predictor import BiLSTMPredictor  # noqa: E402
from vedic_accent.text import split_units  # noqa: E402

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


FIGURES = {"background_accents": notation, "data_alignment": alignment, "data_dependencies": dependencies, "model_step1_words": word_vector,
           "model_step2_letters": letter_step, "model_byt5": byt5, "evaluation_metrics": metrics}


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
