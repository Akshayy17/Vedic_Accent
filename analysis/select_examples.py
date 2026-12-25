#!/usr/bin/env python3
"""Choose the example verses of the documentation by fixed rules and write results/iast/examples.json.

Systems: BiLSTM (seed 18), BiLSTM + Grammar (seed 17), the released models, and ByT5-Sanskrit.
Rules (test split, ties broken by verse number; one verse per hymn):
  grammar_helps   BiLSTM + Grammar has every word right, BiLSTM has the most words wrong
  all_correct     longest verses that both BiLSTM + Grammar and ByT5-Sanskrit get fully right
  byt5_only       ByT5-Sanskrit fully right, BiLSTM + Grammar has the most words wrong
  bilstm_only     BiLSTM + Grammar fully right, ByT5-Sanskrit has the most words wrong
  all_fail        largest number of words that both BiLSTM + Grammar and ByT5-Sanskrit get wrong
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.build_results import align_words, error_type, read_lines  # noqa: E402
from vedic_accent.data import load_split  # noqa: E402
from vedic_accent.text import canonical  # noqa: E402

FILES = {"BiLSTM": "bilstm_letters_only_seed18", "BiLSTM + Grammar": "bilstm_grammar_seed17", "ByT5-Sanskrit": "byt5_sanskrit_full"}
PER_RULE = 3


def main():
    test = load_split("iast", "test")
    preds = {s: read_lines(ROOT / "results/predictions/iast" / f"{f}.txt.gz") for s, f in FILES.items()}
    verses = []
    for i, record in enumerate(test):
        gold = canonical(record["text_accented"], "iast").split()
        entry = {"stanza": record["stanza"], "gold": gold, "systems": {}}
        for s in FILES:
            words = align_words(gold, canonical(preds[s][i], "iast").split())
            entry["systems"][s] = [{"word": w, "result": error_type(g, w, "iast")} for g, w in zip(gold, words)]
        entry["wrong"] = {s: sum(w["result"] != "correct" for w in ws) for s, ws in entry["systems"].items()}
        entry["both_wrong"] = sum(a["result"] != "correct" and b["result"] != "correct" for a, b in
                                  zip(entry["systems"]["BiLSTM + Grammar"], entry["systems"]["ByT5-Sanskrit"]))
        verses.append(entry)

    def pick(keep, key):
        chosen, hymns = [], set()
        for v in sorted((v for v in verses if keep(v["wrong"])), key=lambda v: (-key(v), v["stanza"])):
            hymn = v["stanza"].rsplit(".", 1)[0]
            if hymn not in hymns:
                chosen.append(v)
                hymns.add(hymn)
            if len(chosen) == PER_RULE:
                return chosen
        return chosen

    b, g, t = FILES
    result = {
        "grammar_helps": pick(lambda w: w[g] == 0, lambda v: v["wrong"][b]),
        "all_correct": pick(lambda w: w[g] == 0 and w[t] == 0, lambda v: len(v["gold"])),
        "byt5_only": pick(lambda w: w[t] == 0, lambda v: v["wrong"][g]),
        "bilstm_only": pick(lambda w: w[g] == 0, lambda v: v["wrong"][t]),
        "all_fail": pick(lambda w: True, lambda v: v["both_wrong"]),
    }
    path = ROOT / "results/iast/examples.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"written {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
