# 3. Models

Previous: [Data](2_data.md) · [Overview](../README.md) · Next: [Training](4_training.md)

We compare two approaches. The **BiLSTM** is small, works word by word and can use grammar. **ByT5** is large, was trained on a lot of text beforehand and sees only the raw verse.

## Three ideas needed to read the figures

- **Neural network.** A program that turns input numbers into output numbers by many multiplications and additions. The numbers it multiplies with are called weights. They start at random and are corrected during training until the output is right as often as possible.
- **Vector.** A computer cannot work with the letter *a* or the word class "noun" directly. Each is replaced by a list of numbers, a vector, whose values are learned. The numbers in the figures are the lengths of these lists.
- **BiLSTM** (bidirectional long short-term memory). A network that reads a sequence step by step and keeps a memory of what it has read. *Bidirectional* means that it reads once from left to right and once from right to left, so every position knows what comes before and after it.

## The BiLSTM model

### Step 1: understand the word in its verse

Each word becomes one vector of 256 numbers, joined from five parts. The letters pass through a **CNN** (convolutional neural network), a detector for short patterns, here groups of two, three and four letters such as typical endings. If a field is missing in the corpus, its part is filled with zeros.

![Step 1](../figures/model_step1_words.png)

*The word **agnim** with its real grammar. Below, a BiLSTM runs over all words of the verse, so that every word receives a context vector of 400 numbers that also reflects its neighbours.*

### Step 2: decide letter by letter

The model then looks inside each word. Every letter receives three things: a vector for the letter itself, a vector for its position in the word, and a copy of the word's context from step 1. A second BiLSTM runs over the letters of this one word. The result is a probability for each of the three labels, and the label with the highest probability is chosen.

<p align="center"><img src="../figures/model_step2_letters.png" alt="Step 2" width="700"></p>

*The numbers in the lower part are the real output of the released model for **agnim**. It puts the acute on the **i**, which gives **agním**.*

### The whole model

```mermaid
flowchart TD
  L("Letters, CNN: 96"):::io --> W("Word vector: 256"):::io
  LE("Lemma: 64"):::io --> W
  P("Part of speech: 24"):::io --> W
  MO("Morphology: 6 × 8 = 48"):::io --> W
  DE("Dependency label: 24"):::io --> W
  W --> B1("Step 1: BiLSTM over words: 400"):::gram
  B1 -.-> HA("Head attention: 400"):::byte
  B1 --> J("Word context 400 + letter 96 + position 16"):::io
  HA -.-> J
  J --> LI("Linear: 128"):::io --> B2("Step 2: BiLSTM over letters: 256"):::gram
  B2 --> ML("Linear: 128, then 3"):::io --> O("none, acute or grave"):::io
  classDef io fill:#f3f3f1,stroke:#bdbdb8,color:#191919
  classDef gram fill:#fdeee5,stroke:#f3b591,color:#191919
  classDef byte fill:#e3f6f1,stroke:#8fd3c4,color:#191919
```

*The numbers are vector lengths. "Linear" is a simple layer that turns a vector into one of another length. The dotted path exists only in the variant with the head, which is explained below.*

### Variants

The variants differ only in what step 1 receives. Comparing them shows what each kind of information is worth. The paper calls the first one *BiLSTM Phonetics-Only* and the third one *BiLSTM (+Grammar)*.

| Name | Letters | Lemma, part of speech, morphology | Dependency label | Head |
|---|:---:|:---:|:---:|:---:|
| BiLSTM (letters only) | ✓ | | | |
| BiLSTM + Morphology | ✓ | ✓ | | |
| BiLSTM + Grammar | ✓ | ✓ | ✓ | |
| BiLSTM + Grammar + Head | ✓ | ✓ | ✓ | ✓ |

In the last variant a word can also look at its head. A learned gate decides, number by number, how much of the head's vector is let through.

```mermaid
flowchart LR
  A("Word: 400"):::io --> G("Gate"):::gram
  B("Its head: 400"):::io --> G
  G --> M("Gate × head: 400"):::gram
  B --> M
  A --> J("Joined: 800"):::io
  M --> J --> L("Linear: 400"):::io
  classDef io fill:#f3f3f1,stroke:#bdbdb8,color:#191919
  classDef gram fill:#fdeee5,stroke:#f3b591,color:#191919
  classDef byte fill:#e3f6f1,stroke:#8fd3c4,color:#191919
```

*If a word has no head inside its verse, the first word of the verse takes that place. The released results were obtained this way.*

## ByT5

ByT5 belongs to the family of **Transformer** models, networks in which every position can look at every other position directly. It reads **bytes**, the smallest units in which a computer stores text. A plain letter is one byte; an accented letter takes two or more. ByT5 has no dictionary and no word list, so rare Sanskrit words are not a special case.

<p align="center"><img src="../figures/model_byt5.png" alt="ByT5" width="635"></p>

*ByT5 has two halves. The encoder reads the whole verse; the decoder then writes the accented verse, one byte after another. The codes 61, 67, … are the bytes, in the usual notation of computers. The accented **í** takes two bytes, c3 and ad.*

We use **ByT5-Sanskrit** (Nehrdich et al., 2024). It has 582 million weights and was **pretrained**, that is, it had already learned from a large amount of Sanskrit text before we **fine-tuned** (trained further) it on our task. Two versions are compared:

- **ByT5-Sanskrit**: all weights are trained further.
- **ByT5-Sanskrit LoRA** (low-rank adaptation): the original weights stay fixed and only small added parts are trained, 0.75% of all weights.

ByT5 receives no grammar. It also rewrites the whole verse, so it could change letters by mistake. The BiLSTM only adds marks and can never change a letter.

## Word lookup, a simple reference

To show how much can be reached by memory alone, we include a method that is not in the paper and does not learn anything: each word gets the accentuation it had most often in the training part, and unknown words stay without marks.

Previous: [Data](2_data.md) · [Overview](../README.md) · Next: [Training](4_training.md)
