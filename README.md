<h1 align="center">Ṛgvedic Accent Prediction</h1>

<p align="center">Anustup Bhattacharyya · Akshay Gaikwad · Rushikesh K. Joshi · Malhar Kulkarni<br>Indian Institute of Technology Bombay</p>

<p align="center"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+"> <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-green" alt="Code: MIT"></a> <a href="data/LICENSE.md"><img src="https://img.shields.io/badge/data%20and%20models-CC%20BY--NC--SA%204.0-lightgrey" alt="Data and models: CC BY-NC-SA 4.0"></a></p>

This page is the complete, illustrated account of the paper *Ṛgvedic Accent Prediction using Syntactic Information*. It explains the problem, the data, the models, the training, the results and the errors, step by step. No knowledge of Sanskrit or of machine learning is needed: every term is explained where it first appears.

The Ṛgveda is the oldest text in Sanskrit. Its words carry a pitch accent: one syllable of a word is spoken on a higher tone, and moving that tone can change the meaning of the word. Many digital texts leave the accent marks out. The models described here read a verse without accents and put the marks back.

| | Roman | Devanagari |
|---|---|---|
| Input | agnim īḷe purohitaṁ yajñasya devam r̥tvijam | अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम् |
| Output | agním īḷe puróhitaṁ yajñásya devám r̥tvíjam | अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज॑म् |

*The beginning of the Ṛgveda: "I praise Agni, the priest, the god of the sacrifice …".*

## Contents

- [1. The project at a glance](#1-the-project-at-a-glance)
- [2. Background: the Vedic accent](#2-background-the-vedic-accent)
- [3. Stage 1: sources](#3-stage-1-sources)
- [4. Stage 2: connecting words with their grammar](#4-stage-2-connecting-words-with-their-grammar)
- [5. Stage 3: turning accents into labels](#5-stage-3-turning-accents-into-labels)
- [6. Stage 4: keeping test hymns apart](#6-stage-4-keeping-test-hymns-apart)
- [7. Stage 5: our model, the BiLSTM with grammar](#7-stage-5-our-model-the-bilstm-with-grammar)
- [8. The comparison model: ByT5](#8-the-comparison-model-byt5)
- [9. Training](#9-training)
- [10. Stage 6: how a prediction is scored](#10-stage-6-how-a-prediction-is-scored)
- [11. Results](#11-results)
- [12. Error analysis: which words fail, and why](#12-error-analysis-which-words-fail-and-why)
- [13. Verses that work and verses that fail](#13-verses-that-work-and-verses-that-fail)
- [14. Comparison with earlier work](#14-comparison-with-earlier-work)
- [15. Limitations](#15-limitations)
- [16. Using the code and the models](#16-using-the-code-and-the-models)
- [17. Licence, citation and references](#17-licence-citation-and-references)

## 1. The project at a glance

<p align="center"><img src="figures/overview_stages.png" alt="The six stages of the project" width="900"></p>

**Figure 1.** *The six stages of the project. Each has its own chapter below.*

The work starts with two editions that contain the accents and one corpus that contains the grammar of every word (stage 1). The words of the editions are connected with their grammar (stage 2). The accents are then removed from the text and kept as labels, which are the answers the models have to learn (stage 3). Whole hymns are set aside for testing (stage 4). Two kinds of model are trained (stage 5), and their output is compared with the editions (stage 6).

<p align="center"><img src="figures/overview_pipeline.png" alt="Upper path: our model, a BiLSTM that works word by word, uses the grammar and gives every letter a label" width="980"></p>

**Figure 2.** *Upper path: our model, a BiLSTM that works word by word, uses the grammar and gives every letter a label. Lower path: ByT5, an existing pretrained model that we use for comparison. It sees only the raw text.*

**Our model is the BiLSTM + Grammar.** A BiLSTM (bidirectional long short-term memory) is a small neural network, a program that learns from examples by adjusting a large set of numbers, called weights. It reads a sequence in both directions. Ours reads the words of a verse together with their grammar: the dictionary form (lemma), the part of speech, the form of the word, such as case and number (morphology), and its role in the sentence (dependency label).

**ByT5 is the comparison.** It is a large network from earlier research that reads and writes text as bytes, the units in which a computer stores text. We use ByT5-Sanskrit, which had already learned from a large amount of Sanskrit text, and train it further on our data.

### The main results

<p align="center"><img src="figures/results_main.png" alt="Word accuracy: the share of words in which every accent mark is right" width="920"></p>

**Figure 3.** *Word accuracy: the share of words in which every accent mark is right. Black lines show the 95% interval, the range in which the value is expected to vary with the choice of test hymns. Word lookup is a simple reference that is not in the paper: each word gets the accentuation it had most often in the training verses.*

**Table 1.** *Word accuracy of the main systems on 2,157 test verses that no model saw in training.*

| System | What it reads | Roman (%) | Devanagari (%) |
|---|---|:---:|:---:|
| Word lookup | remembers the most frequent accentuation of each word | 76.8 | 46.6 |
| BiLSTM without grammar | letters | 79.2 | 63.5 |
| **BiLSTM + Grammar (our model)** | letters and grammar | **90.0** | **73.0** |
| ByT5-Sanskrit (comparison) | bytes; pretrained on Sanskrit text | 91.6 | 80.2 |

1. Grammar adds 10.80 points of word accuracy on Roman text and 9.52 on Devanagari.
2. Almost all of this gain comes from lemma and morphology. The dependency label and the head (the word on which a word depends) add at most 0.2 points on Roman text, no more than the variation between training runs. One likely reason is that only 18% of the test words have a dependency label in the corpus.
3. ByT5-Sanskrit is still more accurate, by 1.56 points on Roman text and 7.24 on Devanagari. It has 582 million weights and was pretrained; our model has 2.6 million and starts from nothing.
4. Our model is better than ByT5-Sanskrit on vocatives, the words used to address someone: 96% against 82% when the vocative opens the verse.

## 2. Background: the Vedic accent

### What a pitch accent is

The Vedas are the oldest Sanskrit texts, and the Ṛgveda is the oldest of them. Their language is called Vedic Sanskrit.

In English, one syllable of a word is louder: *REcord* (noun), *reCORD* (verb). In Vedic Sanskrit, one syllable of a word is higher in pitch, as in a melody. This is called a pitch accent. As in English, moving the accent can change the meaning:

| Word | Accent | Meaning |
|---|---|---|
| bráhman | first syllable | sacred formula |
| brahmán | second syllable | priest |

The hymns were handed down by recitation, with exact pitch, long before they were written. A text without accents has therefore lost a part of the language, and a reader or a speech program cannot recite it correctly.

### Three tones, two ways of writing them

- **Udātta** ("raised") is the high tone. A word normally has one.
- **Anudātta** ("not raised") is the low tone before it.
- **Svarita** ("sounded") is the falling tone after it.

The two scripts mark different tones. **Devanagari**, the script in which Sanskrit is usually written in India, marks the low and the falling tone and leaves the high tone without a mark. The **Roman** transliteration marks the high tone itself, with an acute (´). It uses IAST, the International Alphabet of Sanskrit Transliteration.

<p align="center"><img src="figures/background_accents.png" alt="The word puróhitaṁ (priest) in both scripts" width="760"></p>

**Figure 4.** *The word **puróhitaṁ** ("priest") in both scripts. The pitch line is schematic. In Devanagari the line below the first syllable means "low" and the stroke above the third means "falling"; the high syllable between them has no mark. The last syllable comes after the falling tone and has no mark in either script.*

Roman text has a second, rare mark, the grave (`). It marks a falling tone that stands on its own and does not follow a high tone, as in *svàr* ("sun, heaven"). This is called the independent svarita.

The task of the models is to read a text without these marks and to put them back. In both scripts this means choosing one of three labels for every letter or syllable:

| Script | Unit that gets a label | Labels |
|---|---|---|
| Roman (IAST) | letter | none, acute, grave |
| Devanagari | akṣara (written syllable) | none, anudātta, svarita |

In Devanagari the label *none* does not mean that a syllable is low: the high syllable itself has no mark. It is recognised by the marks around it.

### Why the accent depends on the sentence

The accent of a word cannot always be looked up in a dictionary. The same word can be accented in one verse and unaccented in the next, depending on its role in the sentence. The ancient grammarian Pāṇini described this with rules.

<p align="center"><img src="figures/background_sentence.png" alt="The same kind of word with and without an accent" width="860"></p>

**Figure 5.** *The same kind of word with and without an accent. Red letters carry the high tone. The word in question has a coloured background.*

| Rule | Translation of the examples |
|---|---|
| A **vocative** (a word that addresses someone) has no accent inside a verse line, but is accented on its first syllable at the beginning (Pāṇini 8.1.19 and 6.1.198). | *úpa tvā agne*: "to you, O Agni"; *ágne yáṁ yajñám adhvarám*: "O Agni, the sacrifice, the rite which …" |
| A **finite verb** (a verb with person and number) has no accent in a main clause, unless it begins the line. In a subordinate clause it keeps its accent (Pāṇini 8.1.28 with the exceptions that follow it). | *sá íd devéṣu gachati*: "that indeed goes to the gods"; *viśvátaḥ paribhū́r ási*: "which you are encompassing on every side" |
| Some short **pronouns** of the first and second person never have an accent. | *abhí tvā adhāṁ sáhīyasā*: "I have placed (it) over you with the more powerful (one)" |

A model that sees only letters cannot know whether *agne* addresses the god or whether a clause is subordinate. The project therefore asks how much explicit information about grammar, and about sentence structure in particular, helps a model to place the accents.

### Where the accent falls

<p align="center"><img src="figures/data_accent_position.png" alt="Left: how many marks a word has in the Roman edition" width="900"></p>

**Figure 6.** *Left: how many marks a word has in the Roman edition. Right: words with one acute, by length; each row shows on which syllable the accent falls. All 10,552 verses.*

Almost four of five words have exactly one mark, and one in five has none. In words of two syllables the accent is on the first syllable as often as on the second. In longer words every position is possible. A fixed rule such as "accent the first syllable" would therefore fail for more than half of the words.

## 3. Stage 1: sources

The Ṛgveda has 10 books, 1,028 hymns and 10,552 verses. Two accented editions are combined with a grammatical corpus.

<p align="center"><img src="figures/data_sources.png" alt="From the sources to the dataset" width="940"></p>

**Figure 7.** *From the sources to the dataset. The three sources show the same words: with an acute, with the Devanagari marks, and with their grammar.*

**Table 2.** *The three sources. VedaWeb is the research platform for old Indic texts at the University of Cologne.*

| Source | Gives | Licence |
|---|---|---|
| Aufrecht's edition, from VedaWeb | Roman text with acute and grave | CC BY-NC-SA 4.0 |
| Eichler's edition, from VedaWeb | Devanagari text with anudātta and svarita | CC BY-NC-SA 4.0 |
| Digital Corpus of Sanskrit (DCS) by Oliver Hellwig | grammar of the words | CC BY 4.0 |

## 4. Stage 2: connecting words with their grammar

### Alignment

The editions and the corpus do not agree on what a word is. The corpus splits compounds and spells some sounds differently. The words must therefore be aligned, that is, paired with each other. A program finds the pairing of edition words and corpus words with the smallest total difference over a whole hymn. The method is called dynamic programming. Because the hymn is solved as a whole, one difference in spelling does not shift the words after it.

<p align="center"><img src="figures/data_alignment.png" alt="Three words of the first verse" width="800"></p>

**Figure 8.** *Three words of the first verse. The numbers are similarities between 0 and 1. **īḷe** and **īḍe** are two spellings of one word. **ratnadhā́tamam** is one word in the edition and two in the corpus; the last part carries the ending, so its grammar is used (blue). The bottom row is the grammar found in the corpus: present tense, indicative mood, first person, singular; accusative case, masculine, singular.*

A pair with a similarity below 0.6 is rejected, and the word gets no grammar. This happens for 1.7% of the words.

### What the grammar looks like

**Table 3.** *The kinds of grammar and their names in the data files.*

| Kind | Examples | Name in the files |
|---|---|---|
| Lemma: the dictionary form | *agni* for *agnim* | `lemma` |
| Part of speech | noun, verb, adjective | `upos` (universal part-of-speech tag) |
| Morphology: what the ending expresses | accusative, masculine, singular | `case`, `gender`, `number`, `tense`, `mood`, `person` |
| Dependency label: the role in the sentence | object (`obj`), apposition (`nmod:appos`) | `deprel` (dependency relation) |
| Head: the word it depends on | *īḷe* "I praise" is the head of *agnim* | `head` |

Sanskrit shows in the ending of a word what English shows by word order or small words. *Case* tells whether a noun is, for example, subject, object or addressed person. *Mood* tells whether a verb states, wishes or commands.

The first three kinds describe a word on its own. The last two describe syntax, the structure of the sentence. A sentence can be drawn as a tree of heads and dependents:

<p align="center"><img src="figures/data_dependencies.png" alt="Verse 1.1.1" width="900"></p>

**Figure 9.** *Verse 1.1.1. An arrow points from a head to the word that depends on it. The verb (orange) is the root. The labels name the relation: obj = object, nmod = noun that modifies another noun, appos = apposition (a second name for the same thing), conj = joined on the same level, acl = clause or phrase that describes a noun.*

Not every word has every field. Case does not apply to verbs, and tense does not apply to nouns. The corpus gives dependency labels for only about one word in five. This is important for reading the results on syntax.

<p align="center"><img src="figures/data_grammar_coverage.png" alt="Share of the Roman test words that have a value for each field." width="800"></p>

**Figure 10.** *Share of the Roman test words that have a value for each field.*

## 5. Stage 3: turning accents into labels

The accent marks are removed from the text and kept as one label per letter (Roman) or per written syllable (Devanagari). The text without marks is the input. The labels are the answers that the models learn to predict.

<p align="center"><img src="figures/data_labels.png" alt="The word puróhitaṁ as it is stored in the dataset, in both scripts" width="720"></p>

**Figure 11.** *The word **puróhitaṁ** as it is stored in the dataset, in both scripts. The models see the grey row and have to find the row below it.*

The letter *ś* needs care: in Unicode, the standard for storing characters, it can be written as an *s* with an acute, and it must not be read as an accent.

<p align="center"><img src="figures/data_label_shares.png" alt="How often each label occurs in the whole text" width="820"></p>

**Figure 12.** *How often each label occurs in the whole text. In Roman text the grave occurs only 2,080 times (0.2%), too rarely to be visible in the bar.*

The labels are very uneven. A program that never writes an accent would be right for 86% of the Roman letters, and it would be useless. For this reason letter accuracy alone says little, and training and evaluation must take the rare labels into account.

The format of the data files is described in [data/README.md](data/README.md).

## 6. Stage 4: keeping test hymns apart

A model must be tested on verses it has never seen. Ṛgvedic hymns repeat whole lines as refrains. If single verses were distributed at random, the same line could be in the training part and in the test part, and the score would be too good.

<p align="center"><img src="figures/data_leakage.png" alt="Two ways to split" width="900"></p>

**Figure 13.** *Two ways to split. On the left the refrain of hymn A (red frame) is in both parts. On the right all verses of a hymn stay together. We split by hymn.*

<p align="center"><img src="figures/data_hymn_split.png" alt="The real split" width="900"></p>

**Figure 14.** *The real split. Each small bar is one hymn; each row is one of the ten books. The hymns were assigned at random.*

**Table 4.** *The three parts of the dataset.*

| Part | Used for | Hymns | Verses | Words, Roman | Words, Devanagari | Letters | Syllables |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| train | learning | 719 | 7,403 | 111,119 | 88,242 | 640,846 | 268,368 |
| dev (development) | choosing the best version of a model during training | 103 | 992 | 15,345 | 12,150 | 88,890 | 37,116 |
| test | final score | 206 | 2,157 | 32,735 | 25,847 | 188,326 | 78,689 |
| total | | 1,028 | 10,552 | 159,199 | 126,239 | 918,062 | 384,173 |

## 7. Stage 5: our model, the BiLSTM with grammar

### Three ideas needed to read the figures

- **Neural network.** A program that turns input numbers into output numbers by many multiplications and additions. The numbers it multiplies with are called weights. They start at random and are corrected during training until the output is right as often as possible.
- **Vector.** A computer cannot work with the letter *a* or the word class "noun" directly. Each is replaced by a list of numbers, a vector, whose values are learned. The numbers in the figures are the lengths of these lists.
- **BiLSTM** (bidirectional long short-term memory). A network that reads a sequence step by step and keeps a memory of what it has read. *Bidirectional* means that it reads once from left to right and once from right to left, so every position knows what comes before and after it.

### Overview

The model works in two steps, as a human reader might. It first looks at all words of the verse to understand the role of each word. It then looks inside each word and decides where the accent goes.

<p align="center"><img src="figures/model_architecture.png" alt="The whole BiLSTM model" width="800"></p>

**Figure 15.** *The whole BiLSTM model. The numbers are vector lengths. Linear is a simple layer that turns a vector into one of another length. The dashed box is used only in one variant.*

The following sections go through this figure from top to bottom.

### Step 1a: the shape of the word

The letters of a word pass through a CNN (convolutional neural network), a detector for short patterns. It looks at all groups of two, three and four neighbouring letters. In this way it can recognise endings and typical word beginnings.

<p align="center"><img src="figures/model_letter_patterns.png" alt="The word agnim cut into groups of two, three and four letters" width="880"></p>

**Figure 16.** *The word **agnim** cut into groups of two, three and four letters. For each size there are 32 detectors, and each reports its strongest signal in the word. Together they describe the shape of the word with 96 numbers.*

### Step 1b: adding the grammar

<p align="center"><img src="figures/model_step1_words.png" alt="The word agnim with its real grammar" width="880"></p>

**Figure 17.** *The word **agnim** with its real grammar. Its five parts are joined to one vector of 256 numbers. If a field is missing in the corpus, its part is filled with zeros.*

### Step 1c: reading the verse

<p align="center"><img src="figures/model_reading.png" alt="The BiLSTM over words" width="900"></p>

**Figure 18.** *The BiLSTM over words. One half reads the verse from left to right, the other from right to left. The two memories of each word are joined to a context vector of 400 numbers.*

After this step the vector of *agnim* contains information about the whole verse. This is where the model can learn, for example, that a verb in a subordinate clause behaves differently from a verb in a main clause.

### Step 2: deciding letter by letter

The model now looks inside each word. Every letter receives three things: a vector for the letter itself, a vector for its position in the word, and a copy of the word's context from step 1. A second BiLSTM runs over the letters of this one word. The result is a probability for each of the three labels, and the label with the highest probability is chosen.

<p align="center"><img src="figures/model_step2_letters.png" alt="Step 2 for the word agnim" width="740"></p>

**Figure 19.** *Step 2 for the word **agnim**. The numbers in the lower part are the real output of the released model. It puts the acute on the **i**, which gives **agním**.*

### What grammar changes inside the model

<p align="center"><img src="figures/example_probabilities.png" alt="Verse 5.81.5" width="1000"></p>

**Figure 20.** *Verse 5.81.5. The darker the red, the more certain the model is that the letter carries a mark. First row: the edition. Second row: the BiLSTM without grammar. Third row: the BiLSTM with grammar.*

The words *bhavasi* ("you are") and *deva* ("O god") are unaccented in the edition, the first as the verb of a main clause and the second as a vocative. The model without grammar wants to accent both. The model with grammar leaves them unmarked.

### Variants

The variants differ only in what step 1 receives. Comparing them shows what each kind of information is worth. The paper calls the first one *BiLSTM Phonetics-Only* and the third one *BiLSTM (+Grammar)*.

**Table 5.** *The four variants of the BiLSTM model.*

| Name | Letters | Lemma, part of speech, morphology | Dependency label | Head |
|---|:---:|:---:|:---:|:---:|
| BiLSTM | ✓ | | | |
| BiLSTM + Morphology | ✓ | ✓ | | |
| BiLSTM + Grammar | ✓ | ✓ | ✓ | |
| BiLSTM + Grammar + Head | ✓ | ✓ | ✓ | ✓ |

In the last variant a word can also look at its head. A learned gate decides, number by number, how much of the head's vector is let through.

<p align="center"><img src="figures/model_head_attention.png" alt="Head attention for agnim, whose head is the verb īḷe" width="960"></p>

**Figure 21.** *Head attention for **agnim**, whose head is the verb **īḷe**. If a word has no head inside its verse, the first word of the verse takes that place; the results were obtained this way.*

## 8. The comparison model: ByT5

ByT5 (Xue et al., 2022) is an existing model of the Transformer family, networks in which every position can look at every other position directly. It reads bytes: a plain letter is one byte, an accented letter takes two or more. We use its Sanskrit version, ByT5-Sanskrit (Nehrdich et al., 2024), and train it further on our verses, which is called fine-tuning.

<p align="center"><img src="figures/model_byt5.png" alt="ByT5 reads the verse as bytes and writes the accented verse, one byte after another" width="600"></p>

**Figure 22.** *ByT5 reads the verse as bytes and writes the accented verse, one byte after another. The codes 61, 67, … are the bytes, in the usual notation of computers. The accented **í** takes two bytes, c3 and ad.*

Two ways of fine-tuning are compared. *Full* fine-tuning corrects all 582 million weights. *LoRA* (low-rank adaptation) keeps them fixed and trains only small added parts, 0.75% of all weights. ByT5 receives no grammar.

## 9. Training

The model predicts the labels of a verse, the prediction is compared with the edition, and the weights are corrected. The size of the mistakes is measured by a number called the loss.

One pass through all 7,403 training verses is an epoch. After each epoch the model is tested on the dev part, and the version with the best dev result is kept. The test part is not used for any decision.

<p align="center"><img src="figures/training_curves.png" alt="Three runs per model" width="940"></p>

**Figure 23.** *Three runs per model. Upper row: Roman text. Lower row: Devanagari. With grammar the model learns faster and reaches a higher level.*

Most letters have no accent. A mistake on a rare label therefore counts more in training; the factor is the inverse of how often the label occurs. The model also has to say whether a word has any accent at all. This second small task is used only in training, with a weight of 0.2.

### Settings

The table uses these terms:

- Batch: the group of verses processed together.
- Learning rate: the size of each correction.
- Optimizer: the rule that applies the corrections, here AdamW. Its weight decay keeps the weights small.
- Gradient clipping: a limit for very large corrections.
- Dropout: switching off random parts of the network in training, so that it does not rely on single details.
- Seed: a number that fixes the random starting values. Repeating a run with other seeds shows how much of a result is chance.
- LoRA rank and alpha: the size and the strength of the parts that LoRA adds.
- Macro-F1 and DER: scores, explained in the next chapter.

**Table 6.** *Training settings.*

| | BiLSTM (all variants) | ByT5-Sanskrit | ByT5-Sanskrit LoRA |
|---|:---:|:---:|:---:|
| Epochs | at most 30; stops after 8 without improvement | 10 | 10 |
| Verses per batch | 32 | 16 (Roman), 8 (Devanagari) | 16 (Roman), 8 (Devanagari) |
| Learning rate | 0.003, times 0.95 after each epoch | 0.0001 | 0.0003 |
| Optimizer | AdamW, weight decay 0.01 | AdamW, weight decay 0.01 | AdamW, weight decay 0.01 |
| Gradient clipping | 1.0 | 1.0 | 1.0 |
| Longest verse, in bytes | – | 320 (Roman), 640 (Devanagari) | 320 (Roman), 640 (Devanagari) |
| Dropout | 0.2 | as in the base model | 0.1 in the added parts |
| Best epoch chosen by | dev Macro-F1 | dev DER | dev DER |
| Runs | 3 (seeds 17, 18, 19) | 1 | 1 |
| LoRA rank and alpha | – | – | 32 and 64 |

## 10. Stage 6: how a prediction is scored

<p align="center"><img src="figures/evaluation_metrics.png" alt="A made-up prediction with two mistakes: it adds an accent to īḷe and leaves out the one on yajñásya" width="740"></p>

**Figure 24.** *A made-up prediction with two mistakes: it adds an accent to **īḷe** and leaves out the one on **yajñásya**. Two of four words are right, so word accuracy is 2/4. Two of 25 letters have a wrong label, so letter accuracy is 23/25.*

**Table 7.** *The scores.*

| Score | Meaning | Better |
|---|---|:---:|
| Word accuracy | share of words with every mark right | higher |
| Letter accuracy (syllable accuracy for Devanagari) | share of letters with the right label; high even for weak systems, because most letters have no mark | higher |
| Macro-F1 | average quality over the three labels, each counting the same | higher |
| WER (word error rate) | insertions, deletions and replacements needed to correct the text, per word of the edition; see the note below | lower |
| CER (character error rate) | the same for characters | lower |
| DER (diacritic error rate) | the same for the sequence of accent marks only | lower |

F1 combines two questions. Precision: of the marks the system wrote, how many are right? Recall: of the marks in the edition, how many did it find? F1 is high only if both are high.

### Two notes on the error rates

WER, CER and DER are the scores used by Rajeev P and Kulkarni (2025).

*WER.* In the main table of the paper the unit of WER is not the same for all systems. For the BiLSTM models it is the letter (Roman) or the syllable (Devanagari), because these models label single units. For ByT5, which writes text, it is the whole word. The WER of a BiLSTM and of ByT5 must therefore not be compared with each other. For such a comparison we give a second value, *WER per word*, which counts whole words for every system. CER has a smaller difference of the same kind: it includes the spaces between words for ByT5, but not for the BiLSTM models.

*DER.* The example above has two wrong words, yet its DER is 0. DER compares only the sequence of marks, and both texts contain three acutes. It does not notice that one of them is in the wrong place. Word accuracy is the more reliable score and the one we discuss.

### How certain are the numbers?

The test hymns are only a sample. We draw hymns at random from the test part, with repetition, 10,000 times, and compute the score each time. The range that contains the middle 95% of these values is the 95% interval. The method is called the bootstrap.

To compare two systems, both are scored on the same draws, and we look at the difference. If the interval of the difference does not contain 0, the difference is unlikely to be an accident of the test hymns. The intervals do not include the variation between training runs. For our model, word accuracy varies by about 0.4 points (standard deviation) between runs on Roman text.

## 11. Results

BiLSTM rows are averages of three runs, ByT5 rows are single runs. The best value of each column is bold. Differences between percentages are given in percentage points: from 79% to 90% is 11 points. Two numbers in square brackets are the 95% interval.

### All systems

**Table 8.** *Roman text. The rows BiLSTM, BiLSTM + Grammar, ByT5-Sanskrit LoRA and ByT5-Sanskrit, except the column WER per word, are Table 3 of the paper. The other rows are additional.*

| System | Macro-F1 ↑ | Letter accuracy (%) ↑ | Word accuracy (%) ↑ | WER¹ ↓ | WER per word ↓ | CER ↓ | DER ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Word lookup | 0.8010 | 95.64 | 76.83 | 0.0436 | 0.2319 | 0.0377 | 0.2405 |
| BiLSTM | 0.8807 | 95.58 | 79.22 | 0.0442 | 0.2080 | 0.0383 | 0.2102 |
| BiLSTM + Morphology | 0.9263 | 97.59 | 89.83 | 0.0241 | 0.1017 | 0.0209 | 0.0722 |
| BiLSTM + Grammar | 0.9290 | 97.63 | 90.02 | 0.0237 | 0.0999 | 0.0205 | 0.0717 |
| BiLSTM + Grammar + Head | 0.9242 | 97.67 | 90.09 | 0.0233 | 0.0992 | 0.0202 | 0.0704 |
| ByT5-Sanskrit LoRA | 0.7416 | 92.15 | 71.75 | 0.2792 | 0.2785 | 0.0663 | 0.0898 |
| ByT5-Sanskrit | **0.9370** | **97.98** | **91.58** | 0.0807 | **0.0800** | **0.0178** | **0.0409** |

¹ Counts letters for the BiLSTM models and word lookup, whole words for ByT5. Use *WER per word* to compare them.

**Table 9.** *Devanagari, with the same relation to Table 3 of the paper.*

| System | Macro-F1 ↑ | Syllable accuracy (%) ↑ | Word accuracy (%) ↑ | WER¹ ↓ | WER per word ↓ | CER ↓ | DER ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Word lookup | 0.5950 | 68.93 | 46.57 | 0.3107 | 0.5343 | 0.1191 | 0.5300 |
| BiLSTM | 0.7637 | 78.89 | 63.47 | 0.2111 | 0.3653 | 0.0809 | 0.2140 |
| BiLSTM + Morphology | 0.8167 | 83.66 | 72.94 | 0.1634 | 0.2706 | 0.0626 | 0.1604 |
| BiLSTM + Grammar | 0.8171 | 83.74 | 72.99 | 0.1626 | 0.2702 | 0.0623 | 0.1591 |
| BiLSTM + Grammar + Head | 0.8214 | 84.09 | 73.24 | 0.1591 | 0.2676 | 0.0610 | 0.1589 |
| ByT5-Sanskrit LoRA | 0.5010 | 56.20 | 38.90 | 0.6126 | 0.6126 | 0.1523 | 0.2190 |
| ByT5-Sanskrit | **0.8592** | **87.54** | **80.23** | 0.1977 | **0.1977** | **0.0428** | **0.0972** |

¹ Counts syllables for the BiLSTM models and word lookup, whole words for ByT5.

- Our BiLSTM + Grammar is far ahead of the BiLSTM without grammar on every score, and of ByT5-Sanskrit LoRA. Fully fine-tuned ByT5-Sanskrit remains more accurate: by +1.56&nbsp;[+0.35,&nbsp;+2.34] points of word accuracy on Roman text and +7.24&nbsp;[+6.43,&nbsp;+8.06] on Devanagari.
- Word lookup is a strong reference on Roman text. Memory alone gives 76.8%. The letters-only BiLSTM is 2.4 points better. On Devanagari memory reaches only 46.6%, because the marks on a word also depend on the words next to it.
- LoRA does not work well here. It gives less than word lookup in both scripts. We used one setting and did not search for a better one.
- Devanagari is harder than Roman text. More than 45% of its syllables have a mark, against 14% of the Roman letters, and Devanagari writing often joins several words into one, so there are more chances for an error in each word.

### Does sentence structure help?

<p align="center"><img src="figures/results_morphology_vs_syntax.png" alt="Each row adds one kind of information to the row above" width="800"></p>

**Figure 25.** *Each row adds one kind of information to the row above. Lines show the 95% interval of the difference.*

Lemma and morphology bring almost all of the gain. The dependency label and the head add no more than the variation between runs. With the information we tested, sentence structure does not improve the result beyond lemma and morphology. This is the main answer of the paper.

The following look at the data goes beyond the paper. The corpus gives a dependency label for only 17.6% of the Roman test words. For all other words the model with syntax receives nothing new. We therefore look at the two groups separately.

<p align="center"><img src="figures/results_syntax_where_annotated.png" alt="Effect of the dependency label for words that have one in the corpus and for words that do not." width="800"></p>

**Figure 26.** *Effect of the dependency label for words that have one in the corpus and for words that do not.*

On the Roman words that have a label, the model with the label is better by +0.84 [+0.49, +1.18] points. The difference is positive in each of the three runs, but it varies between 0.2 and 1.4 points. On Devanagari its interval includes 0. Syntax may therefore help where it is annotated, but these results do not prove it. More annotated text is needed.

### Which kind of grammar helps most?

Here the kinds of grammar are added one after another, and a new model is trained at every step, three times each. Such an experiment is called an ablation study.

<p align="center"><img src="figures/results_ablation.png" alt="Word accuracy after each step" width="920"></p>

**Figure 27.** *Word accuracy after each step. Dots are single runs, the line is their average. Each step keeps everything to its left. The vertical axis does not start at 0.*

**Table 10.** *Grammar added step by step, Roman text (Table 4 of the paper).*

| Step | Information added | Macro-F1 | Word accuracy (%) | Change | DER |
|:---:|---|:---:|:---:|:---:|:---:|
| 0 | letters only | 0.8807 | 79.22 | – | 0.2102 |
| 1 | case | 0.9093 | 85.43 | +6.21 | 0.1267 |
| 2 | part of speech | 0.9106 | 86.55 | +1.12 | 0.1130 |
| 3 | dependency label | 0.9080 | 86.45 | -0.09 | 0.1163 |
| 4 | tense | 0.9085 | 86.26 | -0.19 | 0.1234 |
| 5 | person | 0.9133 | 86.76 | +0.50 | 0.1124 |
| 6 | gender | 0.9166 | 87.16 | +0.40 | 0.1078 |
| 7 | number | 0.9163 | 87.28 | +0.12 | 0.1039 |
| 8 | mood | 0.9163 | 86.99 | -0.29 | 0.1101 |
| 9 | lemma | 0.9290 | 90.02 | +3.03 | 0.0717 |

Case brings the largest step on Roman text, and lemma, added last, the second largest. On Devanagari it is the other way round. The order matters: a feature added early can take credit for information that a later one also contains. Changes of a few tenths of a point, in either direction, are within the variation between runs.

### What if the grammar is missing?

<p align="center"><img src="figures/results_grammar_removed.png" alt="Top: the letters-only model" width="820"></p>

**Figure 28.** *Top: the letters-only model. Middle: the model with grammar. Bottom: the same model when the grammar is taken away at test time.*

A model trained with grammar relies on it. Without grammar at test time its word accuracy on Roman text falls to 54.1%, far below the model that never had grammar (79.2%). For plain text the letters-only model must be used.

### Scores for each label

**Table 11.** *Roman text: precision (P), recall (R) and F1. The column BiLSTM + Grammar is Table 5 of the paper.*

| Label | Count | BiLSTM: P / R / F1 | BiLSTM + Grammar: P / R / F1 | ByT5-Sanskrit: P / R / F1 |
|---|:---:|:---:|:---:|:---:|
| none | 161,486 | 0.991 / 0.958 / 0.974 | 0.990 / 0.983 / 0.986 | 0.988 / 0.989 / 0.988 |
| acute | 26,425 | 0.787 / 0.945 / 0.859 | 0.900 / 0.938 / 0.918 | 0.932 / 0.926 / 0.929 |
| grave | 415 | 0.710 / 0.941 / 0.809 | 0.823 / 0.950 / 0.882 | 0.896 / 0.892 / 0.894 |

**Table 12.** *Devanagari: precision (P), recall (R) and F1.*

| Label | Count | BiLSTM: P / R / F1 | BiLSTM + Grammar: P / R / F1 | ByT5-Sanskrit: P / R / F1 |
|---|:---:|:---:|:---:|:---:|
| none | 42,913 | 0.854 / 0.831 / 0.842 | 0.880 / 0.877 / 0.879 | 0.906 / 0.906 / 0.906 |
| anudātta | 20,458 | 0.734 / 0.750 / 0.742 | 0.797 / 0.797 / 0.797 | 0.855 / 0.854 / 0.854 |
| svarita | 15,318 | 0.691 / 0.723 / 0.707 | 0.772 / 0.779 / 0.775 | 0.816 / 0.818 / 0.817 |

<p align="center"><img src="figures/results_confusion.png" alt="Which labels are confused" width="700"></p>

**Figure 29.** *Which labels are confused. Rows show the label in the edition, columns the predicted label. Each percentage is a share of its row. A perfect system would have 100% on the diagonal.*

On Roman text BiLSTM + Grammar finds more of the acutes than ByT5-Sanskrit, but it also writes more acutes that are not in the edition. The grave is rare (415 cases), so its scores are the least certain.

## 12. Error analysis: which words fail, and why

This chapter goes beyond the paper and looks at single words. Numbers refer to Roman text unless stated otherwise.

### Kinds of mistakes

<p align="center"><img src="figures/errors_examples.png" alt="One real example of each kind of mistake from the test part" width="640"></p>

**Figure 30.** *One real example of each kind of mistake from the test part. The first six are from BiLSTM + Grammar, the last one from ByT5-Sanskrit.*

<p align="center"><img src="figures/errors_types.png" alt="All wrong words of each system, divided by kind of mistake" width="920"></p>

**Figure 31.** *All wrong words of each system, divided by kind of mistake. Counts for the BiLSTM models are averages of three runs.*

**Table 13.** *Wrong words by kind of mistake, Roman text.*

| Error | Meaning | BiLSTM | BiLSTM + Grammar | ByT5-Sanskrit |
|---|---|:---:|:---:|:---:|
| wrong place | The right number of marks, but at least one on the wrong unit | 672 | 829 | 1,151 |
| too many marks | More marks than the edition has | 3,343 | 1,197 | 102 |
| too few marks | Fewer marks than the edition has, but not zero | 93 | 115 | 148 |
| mark on unmarked word | The edition has no mark on this word | 2,179 | 547 | 505 |
| all marks missing | The edition has marks, the system wrote none | 461 | 550 | 637 |
| wrong mark | Right place, wrong kind of mark | 55 | 28 | 38 |
| letters changed | The system changed, dropped or added letters | 0 | 0 | 7 |
| **all wrong words** | | **6,802** | **3,266** | **2,588** |

The letters-only BiLSTM writes too many marks. It often gives a word two accents, or accents a word that should have none. A Vedic word normally has only one accent, but nothing in the model enforces this. Grammar removes about half of the wrong words; the largest reductions are in *too many marks* and *mark on unmarked word*. ByT5-Sanskrit rarely writes too many marks on Roman text. Its most frequent mistake is a mark in the wrong place.

### New words are the hard ones

<p align="center"><img src="figures/errors_seen_unseen.png" alt="Word accuracy by what the training part contains" width="820"></p>

**Figure 32.** *Word accuracy by what the training part contains. The number of test words is in brackets.*

Words that always have the same accent are nearly solved. For words that occur with several accentuations, a system must use the context; grammar raises the BiLSTM from 77.4% to 92.3%. Words that were never seen are the hardest for every system.

### Long words are harder

<p align="center"><img src="figures/errors_word_length.png" alt="Word accuracy by word length" width="920"></p>

**Figure 33.** *Word accuracy by word length. Only lengths with at least 100 test words are shown.*

A long word offers more places for the accent, and it is more often new. This is where the pretrained model has its largest advantage: for Roman words of five syllables ByT5-Sanskrit reaches 77%, BiLSTM + Grammar 63% and word lookup 30%.

### Verbs and vocatives

These are the two groups whose accent depends on the sentence (chapter 2).

<p align="center"><img src="figures/errors_verbs_vocatives.png" alt="Word accuracy for verbs and vocatives" width="820"></p>

**Figure 34.** *Word accuracy for verbs and vocatives. The number of words is in brackets. A verse has several lines, and a vocative at the beginning of any of them is accented. The last row is therefore only a part of the vocatives.*

An unaccented verb is the normal case in a main clause, and both BiLSTM + Grammar and ByT5-Sanskrit handle it well. Accented verbs, which stand mostly in subordinate clauses or at the beginning of a line, are harder: 70.1% for BiLSTM + Grammar and 76.6% for ByT5-Sanskrit.

On vocatives our BiLSTM + Grammar is better than ByT5-Sanskrit in every group, because the corpus tells it directly that a word is a vocative. ByT5 has to guess this from the text.

## 13. Verses that work and verses that fail

A [program](analysis/select_examples.py) chose these verses by a fixed rule, which is stated in each caption. No knowledge of Sanskrit is needed to read the figures: green words are right, red words are wrong, and the number on the right counts the wrong words. The BiLSTM rows come from the released models, that is, from one training run.

### Both models are right

<p align="center"><img src="figures/verses_all_correct.png" alt="The longest verse that BiLSTM + Grammar and ByT5-Sanskrit both get completely right." width="1000"></p>

**Figure 35.** *The longest verse that BiLSTM + Grammar and ByT5-Sanskrit both get completely right.*

### Grammar repairs the verse

<p align="center"><img src="figures/verses_grammar_helps.png" alt="Every word is right with BiLSTM + Grammar, and the most words are wrong without grammar." width="1000"></p>

**Figure 36.** *Every word is right with BiLSTM + Grammar, and the most words are wrong without grammar.*

In 5.81.5, *bhavasi* ("you are") and *deva* ("O god") must stay without accent. Without grammar the model accents both. The probabilities behind this verse are shown in chapter 7.

### ByT5-Sanskrit is right and BiLSTM + Grammar is not

<p align="center"><img src="figures/verses_byt5_only.png" alt="Every word is right with ByT5-Sanskrit, and the most words are wrong with BiLSTM + Grammar." width="1000"></p>

**Figure 37.** *Every word is right with ByT5-Sanskrit, and the most words are wrong with BiLSTM + Grammar.*

In verse 1.149.4 no grammar was found for 11 of the 12 words, and the remaining word was paired with a wrong word of the corpus. The model with grammar relies on this information and makes 8 mistakes. The letters-only model does not need it and makes none.

### BiLSTM + Grammar is right and ByT5-Sanskrit is not

<p align="center"><img src="figures/verses_bilstm_only.png" alt="Every word is right with BiLSTM + Grammar, and the most words are wrong with ByT5-Sanskrit." width="1000"></p>

**Figure 38.** *Every word is right with BiLSTM + Grammar, and the most words are wrong with ByT5-Sanskrit.*

In 1.185.11, *pítar* ("O father") and *mā́tar* ("O mother") are accented vocatives.

### Both fail

<p align="center"><img src="figures/verses_all_fail.png" alt="The most words that BiLSTM + Grammar and ByT5-Sanskrit both get wrong." width="1000"></p>

**Figure 39.** *The most words that BiLSTM + Grammar and ByT5-Sanskrit both get wrong.*

In verse 4.40.2, 8 of the 16 word forms never occur in the training part. Verse 8.4.2 lists personal names. In neither case do the training verses help.

## 14. Comparison with earlier work

Three earlier papers train neural models to place Vedic accents. The numbers of different papers cannot be ranked against each other. The texts, the way they are split into training and test parts, and the units that are counted all differ. A split that does not keep hymns together can place the same refrain in both parts and make the task easier.

### Rajeev P and Kulkarni (2025)

*Accent Placement Models for Rigvedic Sanskrit Text.* Devanagari text of the Ṛgveda, 22,740 pairs, 85% / 10% / 5% split balanced by book and hymn length.

<p align="center"><img src="figures/earlier_work.png" alt="Published error rates (grey) next to ours on Devanagari" width="920"></p>

**Figure 40.** *Published error rates (grey) next to ours on Devanagari. Lower is better. The test data are different, so the bars show the order of size, not a ranking.*

**Table 14.** *Published values and our Devanagari results. WER counts whole words in all rows.*

| System | WER ↓ | CER ↓ | DER ↓ | Test data |
|---|:---:|:---:|:---:|---|
| BiLSTM-CRF, published | 0.2367 | 0.0448 | 0.3197 | theirs, 1,137 pairs |
| ByT5 LoRA, published | 0.3614 | 0.1042 | 0.1598 | theirs, 1,137 pairs |
| ByT5 full fine-tuning, published | 0.1023 | 0.0246 | 0.0685 | theirs, 1,137 pairs |
| BiLSTM + Grammar, ours | 0.2702 | 0.0623 | 0.1591 | ours, 2,157 verses |
| ByT5-Sanskrit, ours | 0.1977 | 0.0428 | 0.0972 | ours, 2,157 verses |

(CRF: conditional random field, a last layer that scores whole label sequences.) Rajeev P and Kulkarni also name ByT5-Sanskrit as their ByT5 model. Their published error rates are lower than ours on Devanagari. Part of the gap may come from the split: ours keeps all verses of a hymn in one part. We cannot measure how large this part is, because their corpus was not available to us.

### Other work

- Tsukagoshi and Ohmukai (2025) fine-tune large language models on Roman text of many Vedic works, with a random split. Their best model, Llama 3.1 8B with LoRA, places accents with an F1 of 0.877. For orientation, the acute reaches 0.918 with our BiLSTM + Grammar on our test set.
- Bhattacharyya et al. (2026), our own earlier study, looks at single words without their verse. A BiLSTM with morphological features reaches 60.25% word accuracy there. The present work reads the whole verse, tests syntax separately from morphology, and uses whole unseen hymns for testing.

## 15. Limitations

- The grammar models receive lemma, morphology and syntax from the Digital Corpus of Sanskrit, where experts prepared or checked them. For a new text a program would have to supply this information, with mistakes. The results with grammar are therefore an upper limit for automatic use.
- Only 18% of the Roman test words have a dependency label. The effect of syntax on the whole text cannot be measured well with the present corpus.
- All models are trained and tested on one text, the Ṛgveda. Other Vedic texts differ in language and in the way accents are written.
- A hymn is never divided, but a line that is repeated in another hymn can occur in the training part and in the test part.
- The models can write two accents in one word. A step that applies the rules of the grammarians to the output could correct this.
- The published BiLSTM scores were computed with 32 verses at a time. Shorter verses in such a group are filled up with empty places, and these have a small influence on the result. In our test, with one model per setting, word accuracy was 0.2 to 1.0 points lower when verses were accented one at a time.

## 16. Using the code and the models

```bash
git clone https://github.com/Akshayy17/Vedic_Accent.git
cd Vedic_Accent
pip install -r requirements.txt

python inference.py "agnim īḷe purohitaṁ yajñasya devam r̥tvijam"
# agním īḷe puróhitaṁ yajñásya devám r̥tvíjam
```

| Task | Command |
|---|---|
| Accent a file, one verse per line | `python inference.py --file examples/verses_deva.txt` |
| Accent a verse with its grammar | `python inference.py --grammar examples/verse_with_grammar.json` |
| Compare a verse with the edition | `python inference.py --stanza 01.001.02` |
| Show the probability of each label | `python inference.py "agnim īḷe" --scores` |
| Score a released model on the test part | `python evaluate.py --model bilstm_grammar_iast` |
| Train a BiLSTM | `python train.py --config configs/bilstm_grammar_iast.json --seed 17` |
| Fine-tune ByT5 (needs `requirements-byt5.txt`) | `python train_byt5.py --script iast --output runs/byt5_iast` |

Plain text goes to the letters-only BiLSTM, because the grammar models need the grammar of every word. The four released models are described in [models/README.md](models/README.md), the data format in [data/README.md](data/README.md).

### Rebuilding the results

The predictions of all systems are part of the repository, so all tables and charts can be rebuilt without a GPU:

```bash
pip install -r requirements-dev.txt
python analysis/build_results.py iast
python analysis/build_results.py deva
python analysis/annotation_coverage.py
python analysis/select_examples.py
python analysis/make_figures.py
pytest
```

The scores in the tables of the paper were written down at the end of each training run and are in [results/runs.csv](results/runs.csv). Scoring the released predictions again gives the same values up to 0.0005. `scripts/prepare_data.py` rebuilds the dataset from the original sources.

### Files

```
inference.py, evaluate.py, train.py, train_byt5.py    programs
vedic_accent/    Python package: text, data, model, alignment, scores
configs/         settings of every BiLSTM variant
models/          four trained BiLSTM models
data/            the dataset, split by hymn
results/         predictions of every system and all tables as CSV files
figures/         the figures of this page
analysis/        programs that compute the tables and draw the figures
scripts/         program that builds the dataset
tests/           automatic tests
```

## 17. Licence, citation and references

The code is released under the [MIT licence](LICENSE). The dataset is derived from editions published under CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike), so the dataset, the trained models and the predictions are released under the same licence ([details](data/LICENSE.md)).

```bibtex
@misc{bhattacharyya_rigvedic_accent,
  title  = {Ṛgvedic Accent Prediction using Syntactic Information},
  author = {Bhattacharyya, Anustup and Gaikwad, Akshay and Joshi, Rushikesh K. and Kulkarni, Malhar},
  year   = {2026},
  url    = {https://github.com/Akshayy17/Vedic_Accent}
}
```

- Anustup Bhattacharyya, Akshay Gaikwad, Malhar Kulkarni and Rushikesh Joshi. 2026. [Lexical Accent Prediction in Ṛgvedic Sanskrit Using Morphological Information](https://aclanthology.org/2026.iscls-1.15/). *Proceedings of the 8th International Sanskrit Computational Linguistics Symposium*, pages 213–221.
- Oliver Hellwig. 2010–2024. [The Digital Corpus of Sanskrit (DCS)](https://github.com/OliverHellwig/sanskrit).
- Oliver Hellwig, Salvatore Scarlata, Elia Ackermann and Paul Widmer. 2020. The Treebank of Vedic Sanskrit. *Proceedings of LREC 2020*, pages 5137–5146.
- Edward J. Hu et al. 2022. [LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9). *ICLR 2022*.
- Daniel Kölligan, Claes Neuefeind, Uta Reinöhl, Patrick Sahle et al. 2021. [VedaWeb: Online Research Platform for Old Indic Texts](https://vedaweb.uni-koeln.de).
- Sebastian Nehrdich, Oliver Hellwig and Kurt Keutzer. 2024. [One Model is All You Need: ByT5-Sanskrit, a Unified Model for Sanskrit NLP Tasks](https://aclanthology.org/2024.findings-emnlp.805/). *Findings of EMNLP 2024*, pages 13742–13751.
- Akhil Rajeev P and Annarao Kulkarni. 2025. [Accent Placement Models for Rigvedic Sanskrit Text](https://aclanthology.org/2025.bhasha-1.11/). *Proceedings of BHASHA 2025*, pages 122–126.
- Yuzuki Tsukagoshi and Ikki Ohmukai. 2025. [Automatic Accent Restoration in Vedic Sanskrit with Neural Language Models](https://aclanthology.org/2025.bhasha-1.7/). *Proceedings of BHASHA 2025*, pages 83–90.
- Linting Xue et al. 2022. [ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models](https://aclanthology.org/2022.tacl-1.17/). *Transactions of the ACL* 10, pages 291–306.
