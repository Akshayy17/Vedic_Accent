"""Reading the dataset, building vocabularies and making batches."""
import gzip
import json
from collections import Counter
from pathlib import Path

import torch

from .model import ALL_FEATURES, MORPH_FEATURES
from .text import LABELS, split_units, strip_accents

SPLITS = ("train", "dev", "test")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAD, UNK = "<PAD>", "<UNK>"


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(script, split, data_dir=DATA_DIR):
    """Verses of one split as a list of records (format: data/README.md)."""
    folder = Path(data_dir) / script
    for name in (f"{split}.jsonl.gz", f"{split}.jsonl"):
        if (folder / name).is_file():
            return read_jsonl(folder / name)
    raise FileNotFoundError(f"no {split}.jsonl(.gz) in {folder}")


def feature_value(word, name):
    """Value of one grammar feature, or None if it is missing."""
    if name in MORPH_FEATURES:
        return (word.get("feats") or {}).get(name)
    return word.get(name)


def make_record(text, script, grammar=None):
    """Build a record from plain text. `grammar` is an optional list with one dict per word."""
    words = strip_accents(text, script).split()
    if grammar is not None and len(grammar) != len(words):
        raise ValueError(f"{len(words)} words in the text but {len(grammar)} grammar entries")
    record = {"text_unaccented": " ".join(words), "words": []}
    for i, word in enumerate(words):
        entry = {"word_unaccented": word, "units": [u for u, _ in split_units(word, script)]}
        if grammar is not None:
            entry.update({k: grammar[i].get(k) for k in ("lemma", "upos", "deprel", "head", "feats")})
        record["words"].append(entry)
    return record


class Vocab:
    """Maps symbols to numbers. 0 = missing, 1 = not seen in training."""

    def __init__(self, symbols=()):
        self.index = {PAD: 0, UNK: 1}
        for s in symbols:
            self.add(s)

    def add(self, symbol):
        self.index.setdefault(symbol, len(self.index))

    def __getitem__(self, symbol):
        return self.index.get(symbol, 1)

    def __len__(self):
        return len(self.index)

    def symbols(self):
        return list(self.index)[2:]


def build_vocabs(records):
    """Vocabularies from the training verses only."""
    vocabs = {name: Vocab() for name in ("unit", "char") + ALL_FEATURES}
    for record in records:
        for word in record["words"]:
            for c in word["word_unaccented"]:
                vocabs["char"].add(c)
            for name in ALL_FEATURES:
                value = feature_value(word, name)
                if value:
                    vocabs[name].add(value)
            for unit in word["units"]:
                vocabs["unit"].add(unit)
    return vocabs


def class_weights(records, script):
    """Inverse-frequency weights, so that the rare marks count as much as unmarked letters."""
    counts = Counter(label for r in records for w in r["words"] for label in w["labels"])
    total = sum(counts.values())
    return [total / (len(LABELS[script]) * max(counts[label], 1)) for label in LABELS[script]]


def collate(records, vocabs, script, device="cpu"):
    """Pad a list of verses to one batch of index tensors."""
    n_words = max(len(r["words"]) for r in records)
    n_chars = max(4, max(len(w["word_unaccented"]) for r in records for w in r["words"]))
    n_units = max(len(w["units"]) for r in records for w in r["words"])
    size = (len(records), n_words)
    batch = {
        "chars": torch.zeros(*size, n_chars, dtype=torch.long),
        "units": torch.zeros(*size, n_units, dtype=torch.long),
        "position": torch.zeros(*size, n_units, dtype=torch.long),
        "labels": torch.full((*size, n_units), -100, dtype=torch.long),
        "word_accented": torch.zeros(size, dtype=torch.long),
        "head": torch.zeros(size, dtype=torch.long),
    }
    features = {name: torch.zeros(size, dtype=torch.long) for name in ALL_FEATURES}
    label_index = {label: i for i, label in enumerate(LABELS[script])}
    for b, record in enumerate(records):
        for m, word in enumerate(record["words"]):
            chars = [vocabs["char"][c] for c in word["word_unaccented"]]
            batch["chars"][b, m, :len(chars)] = torch.tensor(chars, dtype=torch.long)
            units = [vocabs["unit"][u] for u in word["units"]]
            batch["units"][b, m, :len(units)] = torch.tensor(units, dtype=torch.long)
            batch["position"][b, m, :len(units)] = torch.arange(len(units))
            # Heads are 1-based inside the verse. A word without a head in the verse
            # (0) points to the first word; this is how the released models were trained.
            batch["head"][b, m] = max(0, min((word.get("head") or 0) - 1, n_words - 1))
            for name in ALL_FEATURES:
                value = feature_value(word, name)
                if value:
                    features[name][b, m] = vocabs[name][value]
            if "labels" in word:
                labels = [label_index[label] for label in word["labels"]]
                batch["labels"][b, m, :len(labels)] = torch.tensor(labels, dtype=torch.long)
                batch["word_accented"][b, m] = int(any(labels))
    batch = {k: v.to(device) for k, v in batch.items()}
    batch["features"] = {k: v.to(device) for k, v in features.items()}
    return batch
