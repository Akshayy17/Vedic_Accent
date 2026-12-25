# 6. Results

Previous: [Evaluation](5_evaluation.md) · [Overview](../README.md) · Next: [Error analysis](7_error_analysis.md)

All numbers are computed on the test part. BiLSTM rows are averages of three runs, ByT5 rows are single runs. The best value of each column is bold.

Differences between percentages are given in percentage points: from 79% to 90% is 11 points. Two numbers in square brackets are the 95% interval, explained in the [previous chapter](5_evaluation.md#how-certain-are-the-numbers). If the interval contains 0, the difference may be due to chance.

## All systems

![Word accuracy of all systems](../figures/results_main.png)

*Black lines show the 95% interval.*

### Roman text

| System | Macro-F1 ↑ | Letter accuracy (%) ↑ | Word accuracy (%) ↑ | WER¹ ↓ | WER per word ↓ | CER ↓ | DER ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Word lookup | 0.8010 | 95.64 | 76.83 | 0.0436 | 0.2319 | 0.0377 | 0.2405 |
| BiLSTM | 0.8807 | 95.58 | 79.22 | 0.0442 | 0.2080 | 0.0383 | 0.2102 |
| BiLSTM + Morphology | 0.9263 | 97.59 | 89.83 | 0.0241 | 0.1017 | 0.0209 | 0.0722 |
| BiLSTM + Grammar | 0.9290 | 97.63 | 90.02 | 0.0237 | 0.0999 | 0.0205 | 0.0717 |
| BiLSTM + Grammar + Head | 0.9242 | 97.67 | 90.09 | 0.0233 | 0.0992 | 0.0202 | 0.0704 |
| ByT5-Sanskrit LoRA | 0.7416 | 92.15 | 71.75 | 0.2792 | 0.2785 | 0.0663 | 0.0898 |
| ByT5-Sanskrit | **0.9370** | **97.98** | **91.58** | 0.0807 | **0.0800** | **0.0178** | **0.0409** |

### Devanagari

| System | Macro-F1 ↑ | Syllable accuracy (%) ↑ | Word accuracy (%) ↑ | WER¹ ↓ | WER per word ↓ | CER ↓ | DER ↓ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Word lookup | 0.5950 | 68.93 | 46.57 | 0.3107 | 0.5343 | 0.1191 | 0.5300 |
| BiLSTM | 0.7637 | 78.89 | 63.47 | 0.2111 | 0.3653 | 0.0809 | 0.2140 |
| BiLSTM + Morphology | 0.8167 | 83.66 | 72.94 | 0.1634 | 0.2706 | 0.0626 | 0.1604 |
| BiLSTM + Grammar | 0.8171 | 83.74 | 72.99 | 0.1626 | 0.2702 | 0.0623 | 0.1591 |
| BiLSTM + Grammar + Head | 0.8214 | 84.09 | 73.24 | 0.1591 | 0.2676 | 0.0610 | 0.1589 |
| ByT5-Sanskrit LoRA | 0.5010 | 56.20 | 38.90 | 0.6126 | 0.6126 | 0.1523 | 0.2190 |
| ByT5-Sanskrit | **0.8592** | **87.54** | **80.23** | 0.1977 | **0.1977** | **0.0428** | **0.0972** |

¹ The WER of BiLSTM systems and word lookup counts letters or syllables, the WER of ByT5 counts whole words ([why](5_evaluation.md)). Use the column *WER per word* to compare them.

The rows *BiLSTM*, *BiLSTM + Grammar*, *ByT5-Sanskrit LoRA* and *ByT5-Sanskrit* and all their columns except *WER per word* are Table 3 of the paper. The other rows are additional.

What the tables show:

- ByT5-Sanskrit with full fine-tuning is the most accurate system in both scripts. Its lead over BiLSTM + Grammar in word accuracy is +1.56&nbsp;[+0.35,&nbsp;+2.34] points on Roman text and +7.24&nbsp;[+6.43,&nbsp;+8.06] on Devanagari.
- Word lookup is a strong reference on Roman text. Memory alone gives 76.8%. The letters-only BiLSTM is just 2.4 points better. On Devanagari memory reaches only 46.6%, because the marks on a word also depend on the words next to it.
- LoRA does not work well here. Training only small added parts of ByT5-Sanskrit gives less than word lookup in both scripts. We used one setting and did not search for a better one.
- Devanagari is harder than Roman text. More than 45% of its syllables have a mark, against 14% of the Roman letters, and Devanagari writing often joins several words into one, so there are more chances for an error in each word.

<details>
<summary>Intervals, variation between runs, and share of fully correct verses</summary>

**Roman text**

| System | Runs | Word accuracy (%) | 95% interval | Spread over seeds | Whole verse right (%) |
|---|:---:|:---:|:---:|:---:|:---:|
| Word lookup | 1 | 76.83 | 75.92 – 77.75 | – | 5.75 |
| BiLSTM | 3 | 79.22 | 78.49 – 79.97 | ±0.13 | 6.35 |
| BiLSTM + Morphology | 3 | 89.83 | 89.29 – 90.39 | ±0.51 | 25.82 |
| BiLSTM + Grammar | 3 | 90.02 | 89.48 – 90.58 | ±0.42 | 26.69 |
| BiLSTM + Grammar + Head | 3 | 90.09 | 89.54 – 90.64 | ±0.12 | 26.29 |
| ByT5-Sanskrit LoRA | 1 | 71.75 | 70.63 – 72.73 | – | 1.99 |
| ByT5-Sanskrit | 1 | 91.58 | 90.41 – 92.45 | – | 33.61 |

**Devanagari**

| System | Runs | Word accuracy (%) | 95% interval | Spread over seeds | Whole verse right (%) |
|---|:---:|:---:|:---:|:---:|:---:|
| Word lookup | 1 | 46.57 | 45.59 – 47.56 | – | 0.23 |
| BiLSTM | 3 | 63.47 | 62.35 – 64.59 | ±0.27 | 2.35 |
| BiLSTM + Morphology | 3 | 72.94 | 71.92 – 73.97 | ±0.14 | 6.38 |
| BiLSTM + Grammar | 3 | 72.99 | 71.95 – 74.03 | ±0.24 | 6.41 |
| BiLSTM + Grammar + Head | 3 | 73.24 | 72.21 – 74.27 | ±0.18 | 6.52 |
| ByT5-Sanskrit LoRA | 1 | 38.90 | 38.06 – 39.75 | – | 0.09 |
| ByT5-Sanskrit | 1 | 80.23 | 79.21 – 81.26 | – | 17.11 |

</details>

## Morphology or syntax?

![Change in word accuracy](../figures/results_morphology_vs_syntax.png)

*Each row adds one kind of information to the row above. Lines show the 95% interval of the difference.*

**Roman text**

| Comparison | Word accuracy (points) | Macro-F1 | DER |
|---|:---:|:---:|:---:|
| letters → + morphology | +10.61&nbsp;[+10.18,&nbsp;+11.05] | +0.0456&nbsp;[+0.0377,&nbsp;+0.0535] | -0.1380&nbsp;[-0.1447,&nbsp;-0.1312] |
| + morphology → + dependency label | +0.19&nbsp;[+0.01,&nbsp;+0.36] | +0.0027&nbsp;[-0.0023,&nbsp;+0.0074] | -0.0005&nbsp;[-0.0023,&nbsp;+0.0013] |
| + dependency label → + head attention | +0.06&nbsp;[-0.10,&nbsp;+0.23] | -0.0047&nbsp;[-0.0088,&nbsp;-0.0003] | -0.0012&nbsp;[-0.0034,&nbsp;+0.0008] |
| BiLSTM + Grammar → ByT5-Sanskrit | +1.56&nbsp;[+0.35,&nbsp;+2.34] | +0.0080&nbsp;[+0.0003,&nbsp;+0.0161] | -0.0308&nbsp;[-0.0347,&nbsp;-0.0270] |

**Devanagari**

| Comparison | Word accuracy (points) | Macro-F1 | DER |
|---|:---:|:---:|:---:|
| letters → + morphology | +9.48&nbsp;[+8.97,&nbsp;+9.97] | +0.0530&nbsp;[+0.0495,&nbsp;+0.0566] | -0.0536&nbsp;[-0.0566,&nbsp;-0.0506] |
| + morphology → + dependency label | +0.04&nbsp;[-0.25,&nbsp;+0.34] | +0.0005&nbsp;[-0.0016,&nbsp;+0.0025] | -0.0012&nbsp;[-0.0038,&nbsp;+0.0012] |
| + dependency label → + head attention | +0.25&nbsp;[-0.05,&nbsp;+0.53] | +0.0043&nbsp;[+0.0022,&nbsp;+0.0064] | -0.0002&nbsp;[-0.0023,&nbsp;+0.0020] |
| BiLSTM + Grammar → ByT5-Sanskrit | +7.24&nbsp;[+6.43,&nbsp;+8.06] | +0.0421&nbsp;[+0.0364,&nbsp;+0.0478] | -0.0619&nbsp;[-0.0665,&nbsp;-0.0575] |

Lemma and morphology bring almost all of the gain. The dependency label and the head add no more than the variation between runs. This answers the question asked in [Background](1_background.md): with the information we tested, sentence structure does not improve the result beyond lemma and morphology.

The following look at the data goes beyond the paper. The corpus gives a dependency label for only 17.6% of the Roman test words. For all other words the model with syntax receives nothing new. The next table separates the two groups.

| Test words | Script | Words | BiLSTM + Morphology | BiLSTM + Grammar | Difference |
|---|---|:---:|:---:|:---:|:---:|
| with dependency label | Roman | 5,769 | 89.63 | 90.47 | +0.84 [+0.49, +1.18] |
| with dependency label | Devanagari | 4,675 | 72.81 | 73.38 | +0.56 [-0.16, +1.28] |
| without dependency label | Roman | 26,938 | 89.87 | 89.92 | +0.05 [-0.15, +0.25] |
| without dependency label | Devanagari | 21,172 | 72.97 | 72.90 | -0.07 [-0.38, +0.24] |

On the Roman words that have a label, the model with the label is better by +0.84 [+0.49, +1.18] points. The difference is positive in each of the three runs, but it varies between 0.2 and 1.4 points. On Devanagari its interval includes 0. Syntax may therefore help where it is annotated, but these results do not prove it. More annotated text is needed.

## Adding one feature at a time

Here the kinds of grammar are added one after another, and a new model is trained at every step. Such an experiment is called an ablation study.

![Word accuracy after each step](../figures/results_ablation.png)

*Dots are single runs, the line is their average. Each step keeps everything to its left. The vertical axis does not start at 0.*

**Roman text**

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

**Devanagari**

| Step | Information added | Macro-F1 | Word accuracy (%) | Change | DER |
|:---:|---|:---:|:---:|:---:|:---:|
| 0 | letters only | 0.7637 | 63.47 | – | 0.2140 |
| 1 | case | 0.7836 | 66.76 | +3.29 | 0.1966 |
| 2 | part of speech | 0.7903 | 68.02 | +1.26 | 0.1892 |
| 3 | dependency label | 0.7913 | 68.28 | +0.26 | 0.1883 |
| 4 | tense | 0.7915 | 68.34 | +0.06 | 0.1864 |
| 5 | person | 0.7910 | 68.23 | -0.11 | 0.1896 |
| 6 | gender | 0.7894 | 68.05 | -0.18 | 0.1914 |
| 7 | number | 0.7961 | 69.03 | +0.98 | 0.1852 |
| 8 | mood | 0.7923 | 68.49 | -0.54 | 0.1895 |
| 9 | lemma | 0.8171 | 72.99 | +4.50 | 0.1591 |

The Roman table is Table 4 of the paper. Case and lemma bring the largest steps. The order matters: a feature added early can take credit for information that a later one also contains. Changes of a few tenths of a point, in either direction, are within the variation between runs.

## What if the grammar is missing?

<p align="center"><img src="../figures/results_grammar_removed.png" alt="Effect of removing the grammar" width="800"></p>

*Top: the letters-only model. Middle: the model with grammar. Bottom: the same model when the grammar is taken away at test time.*

A model trained with grammar relies on it. If the grammar is removed at test time, word accuracy on Roman text falls to 54.1%, far below the model that never had grammar (79.2%). For plain text, use the letters-only model. `inference.py` does this automatically.

## Scores for each label

**Roman text** (P = precision, R = recall)

| Label | Count | BiLSTM: P / R / F1 | BiLSTM + Grammar: P / R / F1 | ByT5-Sanskrit: P / R / F1 |
|---|:---:|:---:|:---:|:---:|
| none | 161,486 | 0.991 / 0.958 / 0.974 | 0.990 / 0.983 / 0.986 | 0.988 / 0.989 / 0.988 |
| acute | 26,425 | 0.787 / 0.945 / 0.859 | 0.900 / 0.938 / 0.918 | 0.932 / 0.926 / 0.929 |
| grave | 415 | 0.710 / 0.941 / 0.809 | 0.823 / 0.950 / 0.882 | 0.896 / 0.892 / 0.894 |

**Devanagari**

| Label | Count | BiLSTM: P / R / F1 | BiLSTM + Grammar: P / R / F1 | ByT5-Sanskrit: P / R / F1 |
|---|:---:|:---:|:---:|:---:|
| none | 42,913 | 0.854 / 0.831 / 0.842 | 0.880 / 0.877 / 0.879 | 0.906 / 0.906 / 0.906 |
| anudātta | 20,458 | 0.734 / 0.750 / 0.742 | 0.797 / 0.797 / 0.797 | 0.855 / 0.854 / 0.854 |
| svarita | 15,318 | 0.691 / 0.723 / 0.707 | 0.772 / 0.779 / 0.775 | 0.816 / 0.818 / 0.817 |

<p align="center"><img src="../figures/results_confusion.png" alt="Confusion matrices" width="652"></p>

*Rows show the label in the edition, columns the predicted label. Each percentage is a share of its row. A perfect system would have 100% on the diagonal.*

On Roman text BiLSTM + Grammar finds more of the acutes than ByT5-Sanskrit, but it also writes more acutes that are not in the edition. The grave is rare (415 cases), so its scores are the least certain.

The same numbers are available as CSV files in [`results/`](../results).

Previous: [Evaluation](5_evaluation.md) · [Overview](../README.md) · Next: [Error analysis](7_error_analysis.md)
