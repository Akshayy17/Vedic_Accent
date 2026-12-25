# 4. Training

Previous: [Models](3_models.md) · [Overview](../README.md) · Next: [Evaluation](5_evaluation.md)

## How a model learns

The model sees a verse, predicts labels, and is corrected towards the right ones. The size of its mistakes is measured by a number called the **loss**. One pass through all 7,403 training verses is an **epoch**. After each epoch the model is tested on the dev part, and the version with the best dev result is kept. The test part is not used for any decision.

![Training curves](../figures/training_curves.png)

*Roman text, three runs per model. With grammar the model learns faster and reaches a higher level.*

## Two details of the BiLSTM training

Most letters have no accent. A model could be right 86% of the time by never writing one. In training, a mistake on a rare label therefore counts more: missing a grave costs the model far more than a mistake on a letter without a mark. The factor is the inverse of how often the label occurs.

The model also has to say whether a word has any accent at all. This is used only in training, with a weight of 0.2.

## Settings

The table uses these terms:

- Batch: the group of verses processed together.
- Learning rate: the size of each correction.
- Optimizer: the rule that applies the corrections, here AdamW. Its weight decay keeps the weights small.
- Gradient clipping: a limit for very large corrections.
- Dropout: switching off random parts of the network in training, so that it does not rely on single details.
- Seed: a number that fixes the random starting values. Repeating a run with other seeds shows how much of a result is chance.
- LoRA rank and alpha: the size and the strength of the parts that LoRA adds.
- Macro-F1 and DER: scores, explained in the [next chapter](5_evaluation.md).

| | BiLSTM (all variants) | ByT5-Sanskrit | ByT5-Sanskrit LoRA |
|---|:---:|:---:|:---:|
| Epochs | at most 30; stops after 8 epochs without improvement | 10 | 10 |
| Verses per batch | 32 | 16 (Roman), 8 (Devanagari) | 16 (Roman), 8 (Devanagari) |
| Learning rate | 0.003, times 0.95 after each epoch | 0.0001 | 0.0003 |
| Optimizer | AdamW, weight decay 0.01 | AdamW, weight decay 0.01 | AdamW, weight decay 0.01 |
| Gradient clipping | 1.0 | 1.0 | 1.0 |
| Longest verse, in bytes | – | 320 (Roman), 640 (Devanagari) | 320 (Roman), 640 (Devanagari) |
| Dropout | 0.2 | as in the base model | 0.1 in the added parts |
| Best epoch chosen by | dev Macro-F1 | dev DER | dev DER |
| Runs | 3 (seeds 17, 18, 19) | 1 | 1 |
| LoRA rank and alpha | – | – | 32 and 64 |

## Commands

```bash
pip install -r requirements-byt5.txt      # only for ByT5
python train.py --config configs/bilstm_grammar_iast.json --seed 17
python train_byt5.py --script iast --output runs/byt5_sanskrit_iast
```

An epoch of the BiLSTM takes about 13 seconds on one GPU, so a full run takes under ten minutes.

Previous: [Models](3_models.md) · [Overview](../README.md) · Next: [Evaluation](5_evaluation.md)
