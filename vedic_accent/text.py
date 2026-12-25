"""Text handling for the two scripts: splitting words into units, removing and adding accent marks.

A *unit* is what receives one accent label:
  iast  one letter of the Roman transliteration (IAST)
  deva  one akshara (written syllable) of Devanagari
"""
import unicodedata

ACUTE, GRAVE = "\u0301", "\u0300"
SVARITA, ANUDATTA = "\u0951", "\u0952"

LABELS = {
    "iast": ["none", "acute", "grave"],
    "deva": ["none", "anudātta", "svarita"],
}
MARKS = {
    "iast": {"none": "", "acute": ACUTE, "grave": GRAVE},
    "deva": {"none": "", "anudātta": ANUDATTA, "svarita": SVARITA},
}
SCRIPTS = tuple(LABELS)

# The letter ś decomposes into s + acute in Unicode. It is swapped for a private
# character while accents are handled, so that it is never read as an accent.
_S, _S_CAP = "\ue000", "\ue001"

_VIRAMA, _AVAGRAHA = "\u094d", "\u093d"
_NASAL_VISARGA = {"\u0901", "\u0902", "\u0903"}
_DEVA_LABEL = {SVARITA: "svarita", ANUDATTA: "anudātta"}


def _protect(text):
    text = unicodedata.normalize("NFC", text)
    return text.replace("ś", _S).replace("Ś", _S_CAP)


def _unprotect(text):
    return unicodedata.normalize("NFC", text.replace(_S, "ś").replace(_S_CAP, "Ś"))


def normalize(text):
    """Unicode NFC with single spaces between words."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def edition_spelling(text):
    """Rewrite common IAST spellings the way the training edition writes them (ṃ as ṁ, ṛ as r̥)."""
    decomposed = unicodedata.normalize("NFD", text)
    decomposed = decomposed.replace("m\u0323", "m\u0307").replace("r\u0323", "r\u0325")
    return unicodedata.normalize("NFC", decomposed)


def strip_accents(text, script):
    """Remove the accent marks and keep every other diacritic."""
    if script == "deva":
        return text.replace(SVARITA, "").replace(ANUDATTA, "")
    decomposed = unicodedata.normalize("NFD", _protect(text))
    return _unprotect("".join(c for c in decomposed if c not in (ACUTE, GRAVE)))


def extract_marks(text, script):
    """The accent marks of a text, in reading order."""
    if script == "deva":
        return [c for c in text if c in (SVARITA, ANUDATTA)]
    return [c for c in unicodedata.normalize("NFD", _protect(text)) if c in (ACUTE, GRAVE)]


def _split_iast(word):
    units, base, label = [], [], "none"
    for c in unicodedata.normalize("NFD", _protect(word)):
        if c == ACUTE:
            label = "acute"
        elif c == GRAVE:
            label = "grave"
        elif unicodedata.category(c) == "Mn":
            base.append(c)
        else:
            if base:
                units.append((_unprotect("".join(base)), label))
            base, label = [c], "none"
    if base:
        units.append((_unprotect("".join(base)), label))
    return units


def _is_vowel(c):
    return 0x0904 <= ord(c) <= 0x0914


def _is_consonant(c):
    return 0x0915 <= ord(c) <= 0x0939 or 0x0958 <= ord(c) <= 0x095F


def _split_deva(word):
    chunks, cur, label = [], [], "none"
    closed = False      # an independent vowel takes only nasal signs, visarga and accents
    for c in word:
        if c in _DEVA_LABEL:
            if cur:
                label = _DEVA_LABEL[c]
            elif chunks:
                chunks[-1] = (chunks[-1][0], _DEVA_LABEL[c])
            continue
        starts_unit = (
            _is_vowel(c)
            or (_is_consonant(c) and not (cur and cur[-1] == _VIRAMA))
            or (closed and c not in _NASAL_VISARGA)
        )
        if starts_unit and cur:
            chunks.append(("".join(cur), label))
            cur, label = [], "none"
        if starts_unit:
            closed = _is_vowel(c)
        cur.append(c)
    if cur:
        chunks.append(("".join(cur), label))
    # A final consonant without a vowel (for example म्) belongs to the akshara before it.
    units = []
    for chunk, lab in chunks:
        if chunk.endswith(_VIRAMA) and len(chunk) <= 2 and units:
            prev, prev_lab = units[-1]
            units[-1] = (prev + chunk, prev_lab if prev_lab != "none" else lab)
        else:
            units.append((chunk, lab))
    return units


def split_units(word, script):
    """Split an (accented or plain) word into [(unit, label), ...]."""
    return _split_deva(word) if script == "deva" else _split_iast(word)


def _mark_deva(unit, mark):
    """Insert the mark after the vowel, before a final bare consonant or an avagraha."""
    end = len(unit)
    while end >= 2 and unit[end - 1] == _VIRAMA:
        end -= 2
    if end >= 2 and unit[end - 1] == _AVAGRAHA:
        end -= 1
    return unit[:end] + mark + unit[end:]


def join_units(units, labels, script):
    """Write the labels back onto the units and return the accented word."""
    out = []
    for unit, label in zip(units, labels):
        mark = MARKS[script][label]
        out.append(_mark_deva(unit, mark) if mark and script == "deva" else unit + mark)
    return unicodedata.normalize("NFC", "".join(out))


def canonical(text, script):
    """Rewrite an accented text so that every unit carries at most one mark.

    Gold text and predictions of every system pass through this function before
    scoring, so differences in notation (order of combining signs, the numerals
    of the independent svarita) are never counted as errors. Tokens without any
    letter are dropped.
    """
    words = []
    for word in normalize(text).split():
        units = split_units(word, script)
        if units:
            words.append(join_units([u for u, _ in units], [lab for _, lab in units], script))
    return " ".join(words)


def detect_script(text):
    """'deva' if the text contains any Devanagari character, else 'iast'."""
    return "deva" if any("\u0900" <= c <= "\u097f" for c in text) else "iast"
