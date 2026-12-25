# Trained models

| Folder | Script | Input | Weights | Word accuracy on the test part (%) |
|---|---|---|:---:|:---:|
| `bilstm_letters_iast` | Roman (IAST) | plain text | 1.8 M | 79.37 |
| `bilstm_grammar_iast` | Roman (IAST) | text with grammar | 2.6 M | 89.82 |
| `bilstm_letters_deva` | Devanagari | plain text | 2.2 M | 63.16 |
| `bilstm_grammar_deva` | Devanagari | text with grammar | 2.9 M | 72.73 |

Three runs were trained for each setting, and the run with the best result on the development part is released. The table shows this one run. The paper and the results pages give the average of three runs, so their numbers differ slightly.

Each folder contains `config.json` (settings), `vocab.json` (known letters and grammar values) and `model.safetensors` (weights).

## Which one should I use?

- For plain text: a `letters` model. This is the default of `inference.py`.
- If you have the grammar of every word: a `grammar` model. Pass a JSON file like [examples/verse_with_grammar.json](../examples/verse_with_grammar.json) with `--grammar`. The values must follow the Digital Corpus of Sanskrit.
- Do not give plain text to a `grammar` model. Without grammar it is much worse than a `letters` model (see [Results](../docs/6_results.md#what-if-the-grammar-is-missing)).

The Roman models expect the spelling of the edition: `ṁ` and `r̥`. `inference.py` also accepts `ṃ` and `ṛ` and rewrites them.

## ByT5-Sanskrit

The most accurate system has 582 million weights (2.3 GB) and is too large for this repository. `train_byt5.py` trains it (install `requirements-byt5.txt` first), and `inference.py --byt5 <folder>` uses it. Its predictions for the test part are in [results/predictions](../results/predictions).

## Intended use

The models were made for research on the Ṛgveda. They have not been tested on other texts. Licence: [CC BY-NC-SA 4.0](../data/LICENSE.md).
