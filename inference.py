#!/usr/bin/env python3
"""Add accent marks to Rigvedic Sanskrit verses.

Examples:
  python inference.py "agnim īḷe purohitaṁ yajñasya devam r̥tvijam"
  python inference.py "अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम्"
  python inference.py --file verses.txt --output accented.txt
  python inference.py --grammar examples/verse_with_grammar.json
  python inference.py --stanza 01.001.02
  python inference.py "agnim īḷe" --byt5 runs/byt5_sanskrit_iast/best
"""
import argparse
import json
import sys
from pathlib import Path

from vedic_accent.data import SPLITS, load_split, make_record
from vedic_accent.predictor import BiLSTMPredictor, ByT5Predictor
from vedic_accent.text import LABELS, canonical, detect_script, edition_spelling


def print_scores(record, scores, script):
    """One line per letter or syllable with the probability of each label."""
    print("\t".join(["word", "unit"] + LABELS[script]))
    for word, values in zip(record["words"], scores):
        for unit, probs in zip(word["units"], values):
            print("\t".join([word["word_unaccented"], unit] + [f"{p:.3f}" for p in probs]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="one verse in IAST or Devanagari")
    source.add_argument("--file", help="text file with one verse per line")
    source.add_argument("--grammar", help="JSON file with verses and the grammar of every word")
    source.add_argument("--stanza", help="verse of the dataset, e.g. 01.001.02; its grammar is used and the gold text is shown")
    parser.add_argument("--script", choices=("iast", "deva"), help="default: detected from the text")
    parser.add_argument("--model", help="BiLSTM model folder or name in models/ (default: chosen by script and input)")
    parser.add_argument("--byt5", help="use this fine-tuned ByT5 checkpoint instead of a BiLSTM")
    parser.add_argument("--output", help="write the accented verses to this file")
    parser.add_argument("--scores", action="store_true", help="print the label probabilities (BiLSTM only)")
    parser.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()
    if args.scores and args.byt5:
        parser.error("--scores works with the BiLSTM models only")

    gold = None
    if args.stanza:
        script = args.script or "iast"
        found = [(s, r) for s in SPLITS for r in load_split(script, s) if r["stanza"] == args.stanza]
        if not found:
            sys.exit(f"stanza {args.stanza} not found (format: 01.001.02)")
        split, record = found[0]
        records, gold = [record], canonical(record["text_accented"], script)
        print(f"stanza {args.stanza} ({split} split)")
    elif args.grammar:
        items = json.loads(Path(args.grammar).read_text(encoding="utf-8"))
        script = args.script or detect_script(items[0]["text"])
        records = [make_record(item["text"], script, item["words"]) for item in items]
    else:
        lines = [args.text] if args.text else Path(args.file).read_text(encoding="utf-8").splitlines()
        lines = [line for line in lines if line.strip()]
        if not lines:
            sys.exit("no text given")
        script = args.script or detect_script(lines[0])
        if script == "iast":
            lines = [edition_spelling(line) for line in lines]
        records = [make_record(line, script) for line in lines]
        if any(not any(w["units"] for w in r["words"]) for r in records):
            sys.exit("every line needs at least one word")

    if args.byt5:
        texts = ByT5Predictor(args.byt5, script, device=args.device).predict([r["text_unaccented"] for r in records])
    else:
        kind = "grammar" if (args.grammar or args.stanza) else "letters"
        predictor = BiLSTMPredictor(args.model or f"bilstm_{kind}_{script}", device=args.device)
        if predictor.script != script:
            sys.exit(f"the model reads {predictor.script}, the text is {script}")
        if predictor.features and kind == "letters":
            print("warning: this model needs grammar input; without it use the letters-only model", file=sys.stderr)
        texts, scores = predictor.predict_records(records, return_scores=True)
        if args.scores:
            for record, values in zip(records, scores):
                print_scores(record, values, script)

    if args.output:
        Path(args.output).write_text("\n".join(texts) + "\n", encoding="utf-8")
    else:
        for text in texts:
            print(text)
    if gold is not None:
        print(f"{gold}   (edition)")
        wrong = [p for p, g in zip(texts[0].split(), gold.split()) if p != g]
        print("all words correct" if not wrong else "differs: " + ", ".join(wrong))


if __name__ == "__main__":
    main()
