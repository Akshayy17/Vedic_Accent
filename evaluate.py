#!/usr/bin/env python3
"""Score a model or a file of predictions on one split.

Examples:
  python evaluate.py --model bilstm_grammar_iast
  python evaluate.py --script iast --predictions results/predictions/iast/bilstm_grammar_seed17.txt.gz
  python evaluate.py --script iast --written-text --predictions results/predictions/iast/byt5_sanskrit_full.txt.gz
"""
import argparse
import gzip
import json
from pathlib import Path

from vedic_accent.data import load_split
from vedic_accent.metrics import score_labels, score_text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="BiLSTM model folder, or the name of a folder in models/")
    source.add_argument("--predictions", help="text file (or .gz) with one accented verse per line, in split order")
    parser.add_argument("--written-text", action="store_true",
                        help="the predictions were written out by a text model such as ByT5")
    parser.add_argument("--script", choices=("iast", "deva"), help="needed with --predictions")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--json", help="also write all metrics to this file")
    parser.add_argument("--device")
    args = parser.parse_args()

    if args.model:
        from vedic_accent.predictor import BiLSTMPredictor
        predictor = BiLSTMPredictor(args.model, device=args.device)
        script = predictor.script
        records = load_split(script, args.split)
        predictions = predictor.predict_records(records)
    else:
        if not args.script:
            parser.error("--predictions needs --script")
        script = args.script
        records = load_split(script, args.split)
        opener = gzip.open if args.predictions.endswith(".gz") else open
        with opener(args.predictions, "rt", encoding="utf-8") as f:
            predictions = f.read().split("\n")[:-1]

    if args.written_text:
        result = score_text([r["text_accented"] for r in records], predictions, script)
    else:
        result = score_labels(records, predictions, script)
    for name in ("macro_f1", "unit_accuracy", "word_accuracy", "verse_accuracy", "wer", "wer_words", "cer", "der"):
        print(f"{name:15s} {result[name]:.4f}")
    for label, values in result["per_class"].items():
        print(f"{label:15s} P {values['precision']:.4f}  R {values['recall']:.4f}  F1 {values['f1']:.4f}  n {values['support']}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
