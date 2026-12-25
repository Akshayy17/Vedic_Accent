# 2. Data

Previous: [Background](1_background.md) · [Overview](../README.md) · Next: [Models](3_models.md)

The Ṛgveda has 10 books, 1,028 hymns and 10,552 verses. We combine two accented editions with a grammatical corpus.

```mermaid
flowchart LR
  A("Aufrecht: Roman text"):::io --> D("Align words"):::gram
  B("Eichler: Devanagari text"):::io --> D
  C("Digital Corpus of Sanskrit: grammar"):::io --> D
  D --> E("Accents to labels"):::gram --> F("Split by hymn"):::gram
  F --> G("train"):::byte
  F --> H("dev"):::byte
  F --> I("test"):::byte
  classDef io fill:#f3f3f1,stroke:#bdbdb8,color:#191919
  classDef gram fill:#fdeee5,stroke:#f3b591,color:#191919
  classDef byte fill:#e3f6f1,stroke:#8fd3c4,color:#191919
```

## Sources

| Source | Gives | Licence |
|---|---|---|
| Aufrecht's edition, from VedaWeb | Roman text with acute and grave | CC BY-NC-SA 4.0 |
| Eichler's edition, from VedaWeb | Devanagari text with anudātta and svarita | CC BY-NC-SA 4.0 |
| Digital Corpus of Sanskrit (DCS) by Oliver Hellwig | grammar of the words | CC BY 4.0 |

VedaWeb is the research platform for old Indic texts at the University of Cologne.

## Step 1: connect each word with its grammar

The editions and the corpus do not agree on what a word is. The corpus splits compounds and spells some sounds differently. We therefore **align** them: a program finds the pairing of edition words and corpus words with the smallest total difference over a whole hymn. The method is called dynamic programming. Because the hymn is solved as a whole, one difference in spelling does not shift the words after it.

<p align="center"><img src="../figures/data_alignment.png" alt="Alignment of three words" width="760"></p>

*Three words of the first verse. The numbers are similarities between 0 and 1. **īḷe** and **īḍe** are two spellings of one word. **ratnadhā́tamam** is one word in the edition and two in the corpus; the last part carries the ending, so its grammar is used (blue). The bottom row is the grammar found in the corpus: present tense, indicative mood, first person, singular; accusative case, masculine, singular.*

A pair with a similarity below 0.6 is rejected, and the word gets no grammar. This happens for 1.7% of the words in both scripts.

## What the grammar looks like

| Kind | Examples | Name in the files |
|---|---|---|
| Lemma: the dictionary form | *agni* for *agnim* | `lemma` |
| Part of speech | noun, verb, adjective | `upos` (universal part-of-speech tag) |
| Morphology: what the ending expresses | accusative, masculine, singular | `case`, `gender`, `number`, `tense`, `mood`, `person` |
| Dependency label: the role in the sentence | object (`obj`), apposition (`nmod:appos`) | `deprel` (dependency relation) |
| Head: the word it depends on | *īḷe* "I praise" is the head of *agnim* | `head` |

Sanskrit shows in the ending of a word what English shows by word order or small words. *Case* tells whether a noun is, for example, subject, object or addressed person. *Mood* tells whether a verb states, wishes or commands.

The first three kinds describe a word on its own. The last two describe **syntax**, the structure of the sentence. A sentence can be drawn as a tree of heads and dependents:

![Dependency tree of the first verse](../figures/data_dependencies.png)

*Verse 1.1.1, "I praise Agni, the priest, the god of the sacrifice …". An arrow points from a head to the word that depends on it. The verb (orange) is the root. The labels name the relation: obj = object, nmod = noun that modifies another noun, appos = apposition (a second name for the same thing), conj = joined on the same level, acl = clause or phrase that describes a noun.*

Not every word has every field. Case does not apply to verbs, and tense does not apply to nouns. The corpus gives dependency labels for only about one word in five:

| Field | Roman: test words with a value | Devanagari: test words with a value |
|---|:---:|:---:|
| lemma | 98.5% | 98.6% |
| part of speech | 98.5% | 98.6% |
| case | 68.3% | 68.3% |
| gender | 63.0% | 62.2% |
| number | 82.6% | 82.5% |
| tense | 18.1% | 17.9% |
| mood | 14.3% | 14.4% |
| person | 14.3% | 14.4% |
| dependency label | 17.6% | 18.1% |
| syntactic head in the same verse | 14.9% | 14.4% |

## Step 2: turn accents into labels

The accent marks are removed from the text and kept as one label per letter (Roman) or per written syllable (Devanagari). The text without marks is the input, and the labels are what the models learn to predict:

| Word in the edition | a | g | n | í | m |
|---|:---:|:---:|:---:|:---:|:---:|
| Input | a | g | n | i | m |
| Label | none | none | none | acute | none |

 The letter *ś* needs care: in Unicode it is stored like an *s* with an acute, and it must not be read as an accent.

![Share of each label](../figures/data_label_shares.png)

*In Roman text 86% of the letters have no mark, and the grave occurs only 2,080 times (0.2%, too narrow to be visible).*

## Step 3: split by hymn

A model must be tested on verses it has never seen. Ṛgvedic hymns repeat whole lines as refrains. If single verses were distributed at random, the same line could be in the training part and in the test part, and the score would be too good. We therefore assign whole hymns to one of three parts.

![Which hymn belongs to which part](../figures/data_hymn_split.png)

*Each small bar is one hymn; each row is one of the ten books.*

| Part | Used for | Hymns | Verses | Words, Roman | Words, Devanagari |
|---|---|:---:|:---:|:---:|:---:|
| train | learning | 719 | 7,403 | 111,119 | 88,242 |
| dev (development) | choosing the best version of a model during training | 103 | 992 | 15,345 | 12,150 |
| test | final score | 206 | 2,157 | 32,735 | 25,847 |

The word counts differ because the Devanagari edition joins neighbouring words in writing more often. The Roman test text also contains 28 stray accent signs without a letter, which the paper counts as words. Lines that are repeated in *different* hymns can still occur in two parts.

The file format is described in [data/README.md](../data/README.md).

Previous: [Background](1_background.md) · [Overview](../README.md) · Next: [Models](3_models.md)
