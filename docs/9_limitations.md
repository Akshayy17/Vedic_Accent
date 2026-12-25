# 9. Limitations

Previous: [Earlier work](8_earlier_work.md) · [Overview](../README.md)

- The grammar models receive lemma, morphology and syntax from the Digital Corpus of Sanskrit, where experts prepared or checked them. For a new text a program would have to supply this information, with mistakes. The results with grammar are therefore an upper limit for automatic use.
- Only 18% of the Roman test words have a dependency label. The effect of syntax on the whole text cannot be measured well with the present corpus.
- All models are trained and tested on one text, the Ṛgveda. Other Vedic texts differ in language and in the way accents are written.
- A hymn is never divided, but a line that is repeated in another hymn can occur in the training part and in the test part.
- The BiLSTM results are averages of three runs, the ByT5 results are single runs.
- ByT5-Sanskrit had read a large amount of Sanskrit before our training. We did not check whether this text contains accented verses of the Ṛgveda.
- The models can write two accents in one word. A step that applies the rules of the grammarians to the output could correct this.
- The published BiLSTM scores were computed with 32 verses at a time. Shorter verses in such a group are filled up with empty places, and these have a small influence on the result. If verses are accented one at a time, the output can differ slightly. In our test, with one model per setting, word accuracy was 0.2 to 1.0 points lower.
- The output is a prediction. It should be checked before it is used for study or recitation.

Previous: [Earlier work](8_earlier_work.md) · [Overview](../README.md)
