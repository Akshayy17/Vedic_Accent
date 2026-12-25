# 5. Evaluation

Previous: [Training](4_training.md) · [Overview](../README.md) · Next: [Results](6_results.md)

Every system is scored in the same way: the accented text it produces is compared with the edition. All scores come from one program, [`vedic_accent/metrics.py`](../vedic_accent/metrics.py).

## An example

<p align="center"><img src="../figures/evaluation_metrics.png" alt="A prediction with two wrong words" width="700"></p>

*The prediction adds an accent to **īḷe** and leaves out the one on **yajñásya**. Two of four words are right, so word accuracy is 2/4. Two of 25 letters have a wrong label, so letter accuracy is 23/25. The DER of 0 is explained below.*

| Score | Meaning | Better |
|---|---|:---:|
| **Word accuracy** | share of words with every mark right | higher |
| **Letter accuracy** (syllable accuracy for Devanagari) | share of letters with the right label; high even for weak systems, because most letters have no mark | higher |
| **Macro-F1** | average quality over the three labels, each counting the same | higher |
| **WER** (word error rate) | insertions, deletions and replacements needed to correct the text, per word of the edition; see the note below | lower |
| **CER** (character error rate) | the same for characters | lower |
| **DER** (diacritic error rate) | the same for the sequence of accent marks only | lower |

**F1** combines two questions. **Precision (P)**: of the marks the system wrote, how many are right? **Recall (R)**: of the marks in the edition, how many did it find? F1 is high only if both are high.

WER, CER and DER are the scores used by Rajeev P and Kulkarni (2025).

### A note on WER

In the paper's main table the unit of WER is not the same for all systems. For the BiLSTM models it is the letter (Roman) or the syllable (Devanagari), because these models label single units. For ByT5, which writes text, it is the whole word. The WER of a BiLSTM and of ByT5 must therefore not be compared with each other. CER has a smaller difference of the same kind: it includes the spaces between words for ByT5, but not for the BiLSTM models. For a fair comparison of WER we give a second value, *WER per word*, which counts whole words for every system.

### A limit of DER

The example has two wrong words, yet its DER is 0. DER compares only the sequence of marks, and both texts contain three acutes. It does not notice that one of them is in the wrong place. We report DER because earlier work uses it, but word accuracy is the more reliable score and the one we discuss.

## How certain are the numbers?

The test hymns are only a sample. We draw hymns at random from the test part, with repetition, 10,000 times, and compute the score each time. The interval contains the middle 95% of these values. This is the 95% interval, and the method is called the bootstrap.

To compare two systems, both are scored on the same random draws, and we look at the difference. If the interval of the difference does not contain 0, the difference is unlikely to be an accident of the test hymns.

Results of BiLSTM models are averages of three runs. The intervals describe the choice of hymns, not the variation between runs, which is given separately.

## Details of the scoring

- The scores of the paper were written down by the training program at the end of each run. They are in [`results/runs.csv`](../results/runs.csv), and the tables use their averages. Scoring the released predictions again gives the same values up to 0.0005; an automatic test checks this.
- Word accuracy compares the first predicted word with the first word of the edition, the second with the second, and so on. If ByT5 leaves out a word, the words after it count as wrong.
- ByT5 output is matched with the edition letter by letter to compute Macro-F1 and letter accuracy. A letter that is missing in the output counts as *none*.
- *WER per word* and the [error analysis](7_error_analysis.md) first bring both texts to the same notation, with one mark per letter or syllable, and pair the words by content instead of position.

Previous: [Training](4_training.md) · [Overview](../README.md) · Next: [Results](6_results.md)
