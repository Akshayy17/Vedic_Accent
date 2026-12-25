import csv
from pathlib import Path

import pytest

from analysis.build_results import read_lines
from vedic_accent.data import load_split
from vedic_accent.metrics import score_labels, score_text

ROOT = Path(__file__).resolve().parent.parent
GOLD = "agním īḷe puróhitaṁ"


def test_perfect_prediction():
    result = score_text([GOLD], [GOLD], "iast")
    assert result["wer"] == result["cer"] == result["der"] == 0
    assert result["unit_accuracy"] == result["word_accuracy"] == 1


def test_accent_on_wrong_letter():
    """The number of marks is right, so DER does not see the error."""
    result = score_text([GOLD], ["ágnim īḷe puróhitaṁ"], "iast")
    assert result["wer"] == pytest.approx(1 / 3)
    assert result["word_accuracy"] == pytest.approx(2 / 3)
    assert result["der"] == 0
    assert result["unit_accuracy"] == pytest.approx(15 / 17)


def test_missing_accent():
    result = score_text([GOLD], ["agnim īḷe puróhitaṁ"], "iast")
    assert result["der"] == pytest.approx(1 / 2)
    assert result["per_class"]["acute"]["recall"] == pytest.approx(1 / 2)


def test_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        score_text([GOLD], [], "iast")


@pytest.mark.parametrize("script", ["iast", "deva"])
@pytest.mark.parametrize("system", ["bilstm_letters_only_seed17", "bilstm_grammar_seed17", "byt5_sanskrit_full"])
def test_predictions_give_the_logged_scores(script, system):
    """The released predictions reproduce the scores logged when the model was trained."""
    with open(ROOT / "results/runs.csv", encoding="utf-8") as f:
        logged = next(r for r in csv.DictReader(f) if r["script"] == script and r["run"] == system)
    records = load_split(script, "test")
    lines = read_lines(ROOT / f"results/predictions/{script}/{system}.txt.gz")
    if system.startswith("byt5"):
        result = score_text([r["text_accented"] for r in records], lines, script)
    else:
        result = score_labels(records, lines, script)
    for name in ("macro_f1", "unit_accuracy", "word_accuracy", "wer", "cer", "der"):
        assert result[name] == pytest.approx(float(logged[name]), abs=5e-4), name
