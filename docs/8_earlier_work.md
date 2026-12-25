# 8. Earlier work

Previous: [Error analysis](7_error_analysis.md) · [Overview](../README.md) · Next: [Limitations](9_limitations.md)

Three earlier papers train neural models to place Vedic accents. The tables give their published numbers.

The numbers of different papers cannot be ranked against each other. The texts, the way they are split into training and test parts, and the units that are counted all differ. A split that does not keep hymns together can place the same refrain in both parts and make the task easier.

## Rajeev P and Kulkarni (2025)

*Accent Placement Models for Rigvedic Sanskrit Text.* Devanagari text of the Ṛgveda, 22,740 pairs, 85% / 10% / 5% split balanced by book and hymn length. 

| System | WER ↓ | CER ↓ | DER ↓ | Test data |
|---|:---:|:---:|:---:|---|
| BiLSTM-CRF, published | 0.2367 | 0.0448 | 0.3197 | theirs, 1,137 pairs |
| ByT5 LoRA, published | 0.3614 | 0.1042 | 0.1598 | theirs, 1,137 pairs |
| ByT5 full fine-tuning, published | 0.1023 | 0.0246 | 0.0685 | theirs, 1,137 pairs |
| BiLSTM + Grammar, ours, Devanagari | 0.2702 | 0.0623 | 0.1591 | ours, 2,157 verses |
| ByT5-Sanskrit, ours, Devanagari | 0.1977 | 0.0428 | 0.0972 | ours, 2,157 verses |

WER counts whole words in all rows of this table. (CRF: conditional random field, a last layer that scores whole label sequences.) Rajeev P and Kulkarni also name ByT5-Sanskrit as their ByT5 model. Their published error rates are lower than ours on Devanagari. Part of the gap may come from the split: ours keeps all verses of a hymn in one part. We cannot measure how large this part is, because their corpus was not available to us.

## Tsukagoshi and Ohmukai (2025)

*Automatic Accent Restoration in Vedic Sanskrit with Neural Language Models.* Roman text of many Vedic works, not only the Ṛgveda; 108,076 text samples, random 8:1:1 split. The score is computed on accented vowels.

| System | Precision ↑ | Recall ↑ | F1 ↑ | CER ↓ | WER ↓ |
|---|:---:|:---:|:---:|:---:|:---:|
| GPT-4.1 nano, fine-tuned | 0.752 | 0.676 | 0.712 | 0.062 | 0.322 |
| Gemini 2.5 Flash, fine-tuned | 0.789 | 0.771 | 0.780 | 0.109 | 0.249 |
| Llama 3.1 8B, fine-tuned with LoRA | 0.916 | 0.841 | 0.877 | 0.096 | 0.161 |

For orientation, on our Roman test set the acute, which is by far the most frequent mark, reaches an F1 of 0.918 with BiLSTM + Grammar and 0.929 with ByT5-Sanskrit.

## Bhattacharyya et al. (2026)

*Lexical Accent Prediction in Ṛgvedic Sanskrit Using Morphological Information*, our own earlier study. It looks at single words of the VedaWeb corpus without their verse, with an 80:20 split.

| System | Word accuracy (%) ↑ |
|---|:---:|
| BiLSTM | 4.05 |
| BiLSTM + morphological features | 60.25 |
| Transformer | 0.61 |
| Transformer + morphological features | 29.82 |

The present work differs in three ways: the model reads the whole verse, syntax is tested separately from morphology, and the test part consists of whole unseen hymns.

## References

- Anustup Bhattacharyya, Akshay Gaikwad, Malhar Kulkarni and Rushikesh Joshi. 2026. [Lexical Accent Prediction in Ṛgvedic Sanskrit Using Morphological Information](https://aclanthology.org/2026.iscls-1.15/). *Proceedings of the 8th International Sanskrit Computational Linguistics Symposium*, pages 213–221.
- Akhil Rajeev P and Annarao Kulkarni. 2025. [Accent Placement Models for Rigvedic Sanskrit Text](https://aclanthology.org/2025.bhasha-1.11/). *Proceedings of BHASHA 2025*, pages 122–126.
- Yuzuki Tsukagoshi and Ikki Ohmukai. 2025. [Automatic Accent Restoration in Vedic Sanskrit with Neural Language Models](https://aclanthology.org/2025.bhasha-1.7/). *Proceedings of BHASHA 2025*, pages 83–90.
- Sebastian Nehrdich, Oliver Hellwig and Kurt Keutzer. 2024. [One Model is All You Need: ByT5-Sanskrit, a Unified Model for Sanskrit NLP Tasks](https://aclanthology.org/2024.findings-emnlp.805/). *Findings of EMNLP 2024*, pages 13742–13751.
- Linting Xue et al. 2022. [ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models](https://aclanthology.org/2022.tacl-1.17/). *Transactions of the ACL* 10, pages 291–306.
- Edward J. Hu et al. 2022. [LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9). *ICLR 2022*.

Previous: [Error analysis](7_error_analysis.md) · [Overview](../README.md) · Next: [Limitations](9_limitations.md)
