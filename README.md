# Ṛgvedic Accent Prediction

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data and models: CC BY-NC-SA 4.0](https://img.shields.io/badge/data%20and%20models-CC%20BY--NC--SA%204.0-lightgrey)](data/LICENSE.md)

Code, data, trained models and complete results for the paper *Ṛgvedic Accent Prediction using Syntactic Information* by Anustup Bhattacharyya, Akshay Gaikwad, Rushikesh K. Joshi and Malhar Kulkarni (IIT Bombay).

The Ṛgveda is the oldest text in Sanskrit. Its words carry a pitch accent: one syllable of a word is spoken on a higher tone, and moving that tone can change the meaning of the word. Many digital texts leave the accent marks out. The models in this repository read a verse without accents and put the marks back.

| | Roman | Devanagari |
|---|---|---|
| Input | agnim īḷe purohitaṁ yajñasya devam r̥tvijam | अग्निमीळे पुरोहितं यज्ञस्य देवमृत्विजम् |
| Output | agním īḷe puróhitaṁ yajñásya devám r̥tvíjam | अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज॑म् |

*The beginning of the Ṛgveda, "I praise Agni, the priest, the god of the sacrifice …".*

```mermaid
flowchart LR
  A("agnim īḷe purohitaṁ"):::io --> B("Words + grammar"):::gram --> C("BiLSTM"):::gram --> D("Label per letter"):::gram --> E("agním īḷe puróhitaṁ"):::io
  A --> F("Bytes"):::byte --> G("ByT5"):::byte --> H("Accented text"):::byte --> E
  classDef io fill:#f3f3f1,stroke:#bdbdb8,color:#191919
  classDef gram fill:#fdeee5,stroke:#f3b591,color:#191919
  classDef byte fill:#e3f6f1,stroke:#8fd3c4,color:#191919
```

*The same verse goes through two kinds of model. One reads words together with their grammar and labels every letter. The other reads raw bytes and writes the accented verse.*

The two models are neural networks: programs that learn from examples by adjusting a large set of numbers, called weights.

- **BiLSTM** (bidirectional long short-term memory) is a small network that reads a sequence in both directions. Here it gives every letter a label.
- **ByT5** is a large network that reads and writes text as bytes, the units in which a computer stores text. We use ByT5-Sanskrit, which was pretrained: it had already learned from a large amount of Sanskrit text.

*Grammar* means four things that are known about a word: its dictionary form (lemma), its part of speech, its form, such as case and number (morphology), and its role in the sentence (dependency label). The text is used in two scripts: Roman letters, and Devanagari, the script in which Sanskrit is usually written in India.

## Main results

Test set: 2,157 verses from 206 hymns that no model saw in training. **Word accuracy** is the share of words in which every accent mark is right.

| System | What it reads | Word accuracy, Roman (%) | Word accuracy, Devanagari (%) |
|---|---|:---:|:---:|
| Word lookup (reference, not in the paper) | remembers the most frequent accentuation of each word | 76.8 | 46.6 |
| BiLSTM | letters | 79.2 | 63.5 |
| BiLSTM + Grammar | letters and grammar | 90.0 | 73.0 |
| ByT5-Sanskrit | bytes; pretrained on Sanskrit text | **91.6** | **80.2** |

What we learned:

1. Grammar adds 10.80 points of word accuracy on Roman text and 9.52 on Devanagari.
2. Almost all of this gain comes from lemma and morphology. The dependency label and the head (the word on which a word depends) add at most 0.2 points on Roman text, no more than the variation between training runs. One likely reason is that only 18% of the test words have a dependency label in the corpus.
3. ByT5-Sanskrit is the most accurate system, although it receives no grammar. It has 582 million weights; the BiLSTM has 2.6 million.
4. The BiLSTM with grammar is better on vocatives, the words used to address someone: 96% against 82% when the vocative opens the verse.

Charts, confidence intervals and error analyses are in the [documentation](#documentation).

## Quick start

```bash
git clone https://github.com/Akshayy17/Vedic_Accent.git
cd Vedic_Accent
pip install -r requirements.txt
```

Accent a verse. The script (Roman or Devanagari) is detected from the text:

```bash
$ python inference.py "agnim īḷe purohitaṁ yajñasya devam r̥tvijam"
agním īḷe puróhitaṁ yajñásya devám r̥tvíjam
```

More ways to use it:

```bash
python inference.py --file examples/verses_deva.txt --output accented.txt   # one verse per line
python inference.py --grammar examples/verse_with_grammar.json              # with the grammar of each word
python inference.py --stanza 01.001.02                                      # compare with the edition
python inference.py "agnim īḷe purohitaṁ" --scores                          # probability of each label
```

From Python:

```python
from vedic_accent.predictor import BiLSTMPredictor

model = BiLSTMPredictor("bilstm_letters_iast")
print(model.predict(["agnim īḷe purohitaṁ yajñasya devam r̥tvijam"])[0])
```

Plain text goes to the letters-only BiLSTM, because the grammar models need the grammar of every word. If you have that grammar, pass it with `--grammar`. See [models/README.md](models/README.md).

## Documentation

Each page explains one stage and starts from zero. Every technical term is explained where it first appears, and again in the [glossary](docs/glossary.md).

| | Stage | Question it answers |
|:---:|---|---|
| 1 | [Background](docs/1_background.md) | What is a Vedic accent, and why does grammar matter for it? |
| 2 | [Data](docs/2_data.md) | Where do the verses and the grammar come from? |
| 3 | [Models](docs/3_models.md) | What happens to a word inside each model? |
| 4 | [Training](docs/4_training.md) | How do the models learn, and with which settings? |
| 5 | [Evaluation](docs/5_evaluation.md) | How is a prediction scored? |
| 6 | [Results](docs/6_results.md) | How good is each system, and what does each kind of grammar add? |
| 7 | [Error analysis](docs/7_error_analysis.md) | Which words work, which fail, and why? |
| 8 | [Earlier work](docs/8_earlier_work.md) | How do the results relate to published systems? |
| 9 | [Limitations](docs/9_limitations.md) | What should not be concluded from the results? |
| | [Reproduction](docs/reproduction.md) | How can every number and figure be rebuilt? |

## Repository layout

```
inference.py          accent new text
train.py              train a BiLSTM model
train_byt5.py         fine-tune a ByT5 model
evaluate.py           score a model or a file of predictions
vedic_accent/         Python package: text handling, data, model, alignment, metrics
configs/              settings of every BiLSTM variant
models/               four trained BiLSTM models, ready to use
data/                 the dataset: 10,552 verses in two scripts, split by hymn
scripts/              rebuild the dataset from the original sources
results/              predictions of every system, and all tables as CSV files
analysis/             programs that compute the tables and draw the figures
docs/, figures/       documentation
tests/                automatic tests
examples/             input files for inference.py
```

## Licence

The code is released under the [MIT licence](LICENSE). The dataset is derived from editions published under CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike), so the dataset, the trained models and the predictions are released under the same licence. See [data/LICENSE.md](data/LICENSE.md).

## Citation

```bibtex
@misc{bhattacharyya_rigvedic_accent,
  title  = {Ṛgvedic Accent Prediction using Syntactic Information},
  author = {Bhattacharyya, Anustup and Gaikwad, Akshay and Joshi, Rushikesh K. and Kulkarni, Malhar},
  year   = {2026},
  url    = {https://github.com/Akshayy17/Vedic_Accent}
}
```

Please also cite the sources of the data: [data/README.md](data/README.md).
