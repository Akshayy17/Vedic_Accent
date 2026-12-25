import pytest

from vedic_accent.data import load_split
from vedic_accent.text import canonical, detect_script, edition_spelling, extract_marks, join_units, split_units, strip_accents


def test_iast_word():
    assert split_units("agním", "iast") == [("a", "none"), ("g", "none"), ("n", "none"), ("i", "acute"), ("m", "none")]
    assert strip_accents("agním", "iast") == "agnim"


def test_palatal_s_is_not_an_accent():
    assert extract_marks("śatá", "iast") == ["\u0301"]
    assert strip_accents("śatá", "iast") == "śata"
    assert split_units("śatá", "iast")[0] == ("ś", "none")


def test_long_and_syllabic_vowels_keep_their_diacritics():
    assert strip_accents("pū́rvebhir ŕ̥ṣibhir", "iast") == "pūrvebhir r̥ṣibhir"


def test_deva_word():
    assert split_units("अ॒ग्निमी॑ळे", "deva") == [("अ", "anudātta"), ("ग्नि", "none"), ("मी", "svarita"), ("ळे", "none")]


def test_deva_mark_goes_before_final_consonant():
    assert join_units(["दे", "वम्"], ["anudātta", "svarita"], "deva") == "दे॒व॑म्"


def test_detect_script():
    assert detect_script("agnim") == "iast"
    assert detect_script("अग्निम्") == "deva"


@pytest.mark.parametrize("script", ["iast", "deva"])
def test_dataset_round_trip(script):
    """Splitting and joining every dev word gives back its canonical form, units and labels."""
    for record in load_split(script, "dev"):
        for word in record["words"]:
            units = split_units(word["word_accented"], script)
            assert [u for u, _ in units] == word["units"]
            assert [lab for _, lab in units] == word["labels"]
            joined = join_units(word["units"], word["labels"], script)
            assert split_units(joined, script) == units
            assert canonical(joined, script) == joined


def test_spelling_variants():
    assert edition_spelling("purohitaṃ yajñasya devam ṛtvijam īḷe śatá") == "purohitaṁ yajñasya devam r̥tvijam īḷe śatá"
