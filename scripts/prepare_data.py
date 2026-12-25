#!/usr/bin/env python3
"""Rebuild data/ from the original sources.

Sources (see data/README.md):
  aufrecht.csv, eichler.csv   VedaWeb, rigveda/versions
  conllu folder               Digital Corpus of Sanskrit, folder of the Rigveda

Example:
  python scripts/prepare_data.py --script iast --edition raw/aufrecht.csv --dcs raw/conllu --output data
"""
import argparse
import csv
import gzip
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vedic_accent.align import MIN_SIMILARITY, align_hymn, plain_form  # noqa: E402
from vedic_accent.model import MORPH_FEATURES  # noqa: E402
from vedic_accent.text import split_units, strip_accents  # noqa: E402

SPLIT_SEED, TEST_SHARE, DEV_SHARE = 17, 0.20, 0.10


def read_edition(path):
    """Join the quarter verses of an edition: {stanza id: accented text}."""
    parts = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 3 and row[0].strip():
                parts[row[0].strip()].append((row[1].strip(), row[2].strip()))
    return {v: " ".join(t for _, t in sorted(p, key=lambda x: (len(x[0]), x[0]))) for v, p in parts.items()}


def read_conllu(path):
    tokens, sentence_start = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            col = line.strip().split("\t")
            if line.startswith("#") or len(col) < 8 or not col[0].isdigit():
                continue
            if col[0] == "1":
                sentence_start = len(tokens)
            given = dict(x.split("=", 1) for x in col[5].split("|") if "=" in x)
            given = {k.lower(): v for k, v in given.items()}
            none = lambda x: None if x == "_" else x  # noqa: E731
            tokens.append({
                "form": plain_form(col[1]), "lemma": none(col[2]), "upos": none(col[3]), "deprel": none(col[7]),
                "head": int(col[6]) if col[6].isdigit() else 0, "sentence_start": sentence_start,
                "feats": {k: given.get(k) for k in MORPH_FEATURES},
            })
    return tokens


def split_of_hymns(hymns):
    """Whole hymns go to train, dev or test."""
    order = sorted(hymns)
    random.Random(SPLIT_SEED).shuffle(order)
    n_test, n_dev = round(len(order) * TEST_SHARE), round(len(order) * DEV_SHARE)
    return {h: "test" if i < n_test else "dev" if i < n_test + n_dev else "train" for i, h in enumerate(order)}


def comparison_form(word, script):
    if script == "deva":
        from indic_transliteration.sanscript import DEVANAGARI, IAST, transliterate
        word = transliterate(word, DEVANAGARI, IAST)
    return plain_form(word)


def build_hymn(stanzas, tokens, script):
    records, places = [], []
    for stanza, text in stanzas:
        words = []
        for w in text.split():
            units = split_units(w, script)
            places.append((len(records), len(words)))
            words.append({"word_unaccented": strip_accents(w, script), "word_accented": w,
                          "units": [u for u, _ in units], "labels": [lab for _, lab in units]})
        records.append({"stanza": stanza, "text_unaccented": strip_accents(text, script), "text_accented": text, "words": words})

    forms = [comparison_form(records[r]["words"][w]["word_accented"], script) for r, w in places]
    matches = [m if m and m[2] >= MIN_SIMILARITY else None for m in align_hymn(forms, [t["form"] for t in tokens])]
    owner = {t: i for i, m in enumerate(matches) if m for t in range(m[0], m[0] + m[1])}
    for i, ((r, w), match) in enumerate(zip(places, matches)):
        entry = {"lemma": None, "upos": None, "deprel": None, "head": 0,
                 "feats": dict.fromkeys(MORPH_FEATURES), "align_sim": 0.0}
        if match:
            token = tokens[match[0] + match[1] - 1]     # the last part of a compound carries the ending
            entry.update({k: token[k] for k in ("lemma", "upos", "deprel", "feats")}, align_sim=round(match[2], 3))
            if token["head"] > 0:
                head = owner.get(token["sentence_start"] + token["head"] - 1)
                if head is not None and head != i and places[head][0] == r:
                    entry["head"] = places[head][1] + 1
        records[r]["words"][w].update(entry)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", choices=("iast", "deva"), required=True)
    parser.add_argument("--edition", required=True, help="aufrecht.csv for iast, eichler.csv for deva")
    parser.add_argument("--dcs", required=True, help="folder with the CoNLL-U files of the Rigveda")
    parser.add_argument("--output", required=True)
    parser.add_argument("--hymns", type=int, help="build only the first N hymns (quick check)")
    args = parser.parse_args()

    hymns = defaultdict(list)
    for stanza, text in sorted(read_edition(args.edition).items()):
        book, hymn = stanza.split(".")[:2]
        hymns[(int(book), int(hymn))].append((stanza, text))
    dcs = {}
    for path in Path(args.dcs).glob("*.conllu"):
        found = re.search(r"ṚV,\s*(\d+),\s*(\d+)", path.name)
        if found:
            dcs[(int(found[1]), int(found[2]))] = path
    split = split_of_hymns(hymns)

    records = {"train": [], "dev": [], "test": []}
    for hymn in sorted(hymns)[:args.hymns]:
        tokens = read_conllu(dcs[hymn]) if hymn in dcs else []
        records[split[hymn]] += build_hymn(hymns[hymn], tokens, args.script)

    folder = Path(args.output) / args.script
    folder.mkdir(parents=True, exist_ok=True)
    for name, items in records.items():
        with open(folder / f"{name}.jsonl.gz", "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
            for r in items:
                g.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
        words = [w for r in items for w in r["words"]]
        print(f"{name}: {len(items)} verses, {len(words)} words, {sum(w['align_sim'] > 0 for w in words)} with grammar")


if __name__ == "__main__":
    main()
