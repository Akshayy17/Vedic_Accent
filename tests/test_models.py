import pytest

from vedic_accent.data import load_split, make_record
from vedic_accent.metrics import score_labels
from vedic_accent.predictor import BiLSTMPredictor
from vedic_accent.text import strip_accents


@pytest.mark.parametrize("name", ["bilstm_letters_iast", "bilstm_grammar_iast", "bilstm_letters_deva", "bilstm_grammar_deva"])
def test_released_model(name):
    """Each released model loads, keeps the letters of the verse and beats a floor on 64 dev verses."""
    predictor = BiLSTMPredictor(name, device="cpu")
    records = load_split(predictor.script, "dev")[:64]
    texts = predictor.predict_records(records)
    result = score_labels(records, texts, predictor.script)     # fails if a letter was changed
    assert result["word_accuracy"] > {"iast": 0.7, "deva": 0.5}[predictor.script]


def test_plain_text_input():
    predictor = BiLSTMPredictor("bilstm_letters_iast", device="cpu")
    text = "agním īḷe puróhitaṁ"
    assert strip_accents(predictor.predict([text])[0], "iast") == "agnim īḷe purohitaṁ"


def test_grammar_must_match_words():
    with pytest.raises(ValueError):
        make_record("agnim īḷe", "iast", [{}])
