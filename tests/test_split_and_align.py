import pytest

from vedic_accent.align import align_hymn, plain_form
from vedic_accent.data import SPLITS, load_split


@pytest.mark.parametrize("script", ["iast", "deva"])
def test_no_hymn_in_two_splits(script):
    hymns = [{r["stanza"].rsplit(".", 1)[0] for r in load_split(script, s)} for s in SPLITS]
    assert [len(h) for h in hymns] == [719, 103, 206]
    assert not (hymns[0] & hymns[1] or hymns[0] & hymns[2] or hymns[1] & hymns[2])


def test_compound_is_matched_to_two_tokens():
    words = [plain_form(w) for w in ("hótāraṁ", "ratnadhā́tamam")]
    tokens = [plain_form(t) for t in ("hotāram", "ratna", "dhātamam")]
    assert [(a, k) for a, k, _ in align_hymn(words, tokens)] == [(0, 1), (1, 2)]


def test_missing_token_does_not_shift_later_words():
    result = align_hymn(["agnih", "purvebhir", "rsibhir"], ["agnih", "rsibhir"])
    assert result[1] is None
    assert result[2][0] == 1
