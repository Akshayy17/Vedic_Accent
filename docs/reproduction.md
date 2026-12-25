# Reproduction

[Overview](../README.md)

## Without a GPU

The predictions of all systems are part of the repository, so all tables and charts can be rebuilt on a normal computer in a few minutes.

```bash
pip install -r requirements.txt -r requirements-dev.txt

python analysis/build_results.py iast        # tables and intervals, Roman text
python analysis/build_results.py deva        # tables and intervals, Devanagari
python analysis/annotation_coverage.py       # grammar coverage, effect of syntax where it is annotated
python analysis/select_examples.py           # example verses
python analysis/make_figures.py              # charts

python evaluate.py --model bilstm_grammar_iast    # run a released model on the test part
pytest                                            # automatic tests
```

The diagrams need a browser engine and the Noto fonts: `playwright install chromium`, then `python analysis/make_diagrams.py --fonts <folder with the Noto Sans fonts>`.

## Train the models again

| Result | Command |
|---|---|
| BiLSTM | `python train.py --config configs/bilstm_letters_iast.json --seed 17` |
| BiLSTM + Morphology | `python train.py --config configs/bilstm_morphology_iast.json --seed 17` |
| BiLSTM + Grammar | `python train.py --config configs/bilstm_grammar_iast.json --seed 17` |
| BiLSTM + Grammar + Head | `python train.py --config configs/bilstm_grammar_head_iast.json --seed 17` |
| A step of the feature table | `python train.py --config configs/bilstm_grammar_iast.json --features case upos --seed 17` |
| ByT5-Sanskrit, Roman | `python train_byt5.py --script iast --output runs/byt5_iast` |
| ByT5-Sanskrit, Devanagari | `python train_byt5.py --script deva --batch-size 8 --output runs/byt5_deva` |
| ByT5-Sanskrit LoRA | add `--lora --learning-rate 3e-4` |

Use seeds 17, 18 and 19 for the averages, and the `_deva` files for Devanagari. A new run does not give exactly the same numbers, because the random choices differ between computers and program versions.

## Rebuild the dataset

```bash
# aufrecht.csv and eichler.csv: VedaWeb data, folder rigveda/versions
# conllu/: Digital Corpus of Sanskrit, CoNLL-U files of the Ṛgveda
python scripts/prepare_data.py --script iast --edition raw/aufrecht.csv --dcs raw/conllu --output data
python scripts/prepare_data.py --script deva --edition raw/eichler.csv --dcs raw/conllu --output data
```

CoNLL-U is a table format for grammatical annotation with one word per line. With the versions of the sources that we used, the program rebuilds the released files exactly.

## Files in `results/`

| File | Content |
|---|---|
| `runs.csv` | the scores logged at the end of every training run; source of the paper's tables |
| `predictions/<script>/*.txt.gz` | accented test verses of every system and seed, one per line |
| `<script>/main_results.csv` | all scores with intervals |
| `<script>/differences.csv` | differences between systems with intervals |
| `<script>/per_class.csv` | precision, recall and F1 of each label |
| `<script>/error_types.csv`, `word_groups.csv` | error analysis |
| `<script>/annotation_coverage.csv`, `syntax_subset.csv` | how many words have each kind of grammar, and the effect of syntax on the words that have it |
| `iast/examples.json` | example verses |
| `training_history.csv` | loss and dev scores of each epoch |
