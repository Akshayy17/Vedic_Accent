# 1. Background: the Vedic accent

[Overview](../README.md) · Next: [Data](2_data.md)

## What a pitch accent is

The Vedas are the oldest Sanskrit texts, and the Ṛgveda is the oldest of them. Their language is called Vedic Sanskrit.

In English, one syllable of a word is louder: *REcord* (noun), *reCORD* (verb). In Vedic Sanskrit, one syllable of a word is **higher in pitch**, as in a melody. This is called a **pitch accent**. As in English, moving the accent can change the meaning:

| Word | Accent | Meaning |
|---|---|---|
| bráhman | first syllable | sacred formula |
| brahmán | second syllable | priest |

## Three tones, two ways of writing them

- **Udātta** ("raised"): the high tone. A word normally has one.
- **Anudātta** ("not raised"): the low tone before it.
- **Svarita** ("sounded"): the falling tone after it.

The two scripts mark different tones. **Devanagari**, the Indian script, marks the low and the falling tone and leaves the high tone without a mark. The **Roman** transliteration marks the high tone itself, with an acute (´). It uses IAST, the International Alphabet of Sanskrit Transliteration.

<p align="center"><img src="../figures/background_accents.png" alt="The word puróhitaṁ in both scripts" width="720"></p>

*The word **puróhitaṁ** ("priest"). The pitch line is schematic. The Devanagari line below the first syllable means "low", the stroke above the third means "falling", and the high syllable between them has no mark. The last syllable comes after the falling tone and has no mark in either script.*

Roman text has a second, rare mark, the grave (`). It marks a falling tone that stands on its own and does not follow a high tone, as in *svàr* ("sun, heaven"). This is called the independent svarita.

The task of the models is to read a text without these marks and to put them back. In both scripts this means choosing one of three labels for every letter or syllable:

| Script | Unit that gets a label | Labels |
|---|---|---|
| Roman (IAST) | letter | none, acute, grave |
| Devanagari | akṣara (written syllable) | none, anudātta, svarita |

In Devanagari the label *none* does not mean that a syllable is low: the high syllable itself has no mark. It is recognised by the marks around it.

## Why the accent depends on grammar

The accent of a word cannot always be looked up in a dictionary. The same word can be accented in one verse and unaccented in the next, depending on its role in the sentence. The ancient grammarian Pāṇini described this with rules. The most important ones are:

| Rule | Example |
|---|---|
| A **vocative** (a word that addresses someone) has no accent inside a verse line, but is accented on its first syllable at the beginning (Pāṇini 8.1.19 and 6.1.198). | *úpa tvā **agne*** "to you, O Agni", but ***ágne** yáṁ yajñám* "O Agni, the sacrifice which …" |
| A **finite verb** (a verb with person and number) has no accent in a main clause, unless it begins the line. In a subordinate clause it keeps its accent (Pāṇini 8.1.28 with the exceptions that follow it). | *sá íd devéṣu **gachati*** "that indeed **goes** to the gods", but *viśvátaḥ paribhū́r **ási*** "which you **are** encompassing" |
| Some short **pronouns** of the first and second person never have an accent. | *tvā* "you", *naḥ* "us" |

A model that sees only letters cannot know whether *agne* addresses the god or whether a clause is subordinate. The project therefore asks how much explicit information about grammar, and about sentence structure in particular, helps a model to place the accents.

[Overview](../README.md) · Next: [Data](2_data.md)
