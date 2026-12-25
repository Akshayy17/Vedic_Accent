"""Loading released models and accenting text."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .data import Vocab, collate, make_record
from .model import BiLSTMAccentModel
from .text import LABELS, join_units, normalize, strip_accents

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def save_bilstm(folder, model, vocabs, config):
    """Write config.json, vocab.json and model.safetensors."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    keep = ["unit", "char"] + list(model.features)
    with open(folder / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({k: vocabs[k].symbols() for k in keep}, f, ensure_ascii=False, indent=0)
    with open(folder / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(folder / "model.safetensors"))


class BiLSTMPredictor:
    """Accents verses with a BiLSTM model folder (see models/README.md)."""

    def __init__(self, folder, device=None):
        folder = Path(folder)
        if not (folder / "config.json").is_file() and (MODELS_DIR / folder).is_dir():
            folder = MODELS_DIR / folder
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        symbols = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self.script = self.config["script"]
        self.features = self.config["features"]
        self.vocabs = {name: Vocab(symbols.get(name, ())) for name in
                       set(symbols) | {"lemma", "upos", "deprel", "case", "gender", "number", "tense", "mood", "person"}}
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = BiLSTMAccentModel({k: len(v) for k, v in self.vocabs.items()}, features=self.features,
                                       use_head=self.config["use_head"])
        self.model.load_state_dict(load_file(str(folder / "model.safetensors")))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_records(self, records, batch_size=32, return_scores=False):
        """Accented text of each record; with return_scores also the label probabilities."""
        texts, scores = [], []
        for start in range(0, len(records), batch_size):
            chunk = records[start:start + batch_size]
            logits, _ = self.model(collate(chunk, self.vocabs, self.script, self.device))
            probs = logits.softmax(-1).cpu()
            best = probs.argmax(-1)
            for b, record in enumerate(chunk):
                words, verse_scores = [], []
                for m, word in enumerate(record["words"]):
                    n = len(word["units"])
                    labels = [LABELS[self.script][i] for i in best[b, m, :n].tolist()]
                    words.append(join_units(word["units"], labels, self.script))
                    verse_scores.append(probs[b, m, :n].tolist())
                texts.append(" ".join(words))
                scores.append(verse_scores)
        return (texts, scores) if return_scores else texts

    def predict(self, texts, grammar=None):
        """Accent plain verses. Accent marks already present in the input are removed first."""
        grammar = grammar or [None] * len(texts)
        return self.predict_records([make_record(t, self.script, g) for t, g in zip(texts, grammar)])


class ByT5Predictor:
    """Accents verses with a fine-tuned ByT5 checkpoint (folder or Hugging Face name)."""

    def __init__(self, name_or_path, script, device=None, max_length=None, adapter=None):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.script = script
        self.max_length = max_length or {"iast": 320, "deva": 640}[script]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(adapter or name_or_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(name_or_path)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, texts, batch_size=16):
        out = []
        for start in range(0, len(texts), batch_size):
            chunk = [strip_accents(normalize(t), self.script) for t in texts[start:start + batch_size]]
            enc = self.tokenizer(chunk, padding=True, truncation=True, max_length=self.max_length,
                                 return_tensors="pt").to(self.device)
            ids = self.model.generate(**enc, max_length=self.max_length)
            out += self.tokenizer.batch_decode(ids, skip_special_tokens=True)
        return out
