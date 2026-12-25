# Dataset

10,552 verses of the Ṛgveda, each in two scripts, with accents and grammar.

```
data/iast/{train,dev,test}.jsonl.gz    Roman text, one label per letter
data/deva/{train,dev,test}.jsonl.gz    Devanagari, one label per akṣara (written syllable)
```

Each line is one verse in JSON format. The file is compressed with gzip.

```python
from vedic_accent.data import load_split
verses = load_split("iast", "test")
```

## Format

The first word of verse 1.1.1:

```json
{
  "stanza": "01.001.01",
  "text_unaccented": "agnim īḷe purohitaṁ ...",
  "text_accented": "agním īḷe puróhitaṁ ...",
  "words": [
    {
      "word_unaccented": "agnim",
      "word_accented": "agním",
      "units": ["a", "g", "n", "i", "m"],
      "labels": ["none", "none", "none", "acute", "none"],
      "lemma": "agni",
      "upos": "NOUN",
      "deprel": "obj",
      "head": 2,
      "feats": {"case": "Acc", "gender": "Masc", "number": "Sing", "tense": null, "mood": null, "person": null},
      "align_sim": 1.0
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `stanza` | book, hymn and verse |
| `units`, `labels` | letters or syllables, and the accent of each |
| `lemma` | dictionary form |
| `upos` | universal part-of-speech tag |
| `deprel` | dependency relation, the role in the sentence |
| `head` | position of the governing word in the verse, counted from 1; 0 if the word is the root, or if no head is known in this verse |
| `feats` | morphology; `null` if the category does not apply or is not annotated |
| `align_sim` | similarity between the edition word and the corpus word; 0 if no grammar was found |

The paper prints the same record with `units` and `labels` combined in one list called `subunits`.

How the dataset was made is explained in [the main page](../README.md#3-stage-1-sources).

## Sources

- **Roman text:** Theodor Aufrecht's edition, digital version from [VedaWeb](https://vedaweb.uni-koeln.de) ([data repository](https://github.com/VedaWebProject/vedaweb-data)).
- **Devanagari text:** edition by Detlef Eichler, from VedaWeb.
- **Grammar:** Oliver Hellwig, *The Digital Corpus of Sanskrit (DCS)*, 2010–2024 ([data](https://github.com/OliverHellwig/sanskrit)). The syntactic annotation is described in Hellwig et al. 2020, *The Treebank of Vedic Sanskrit*, LREC 2020.

Licence: [LICENSE.md](LICENSE.md).
