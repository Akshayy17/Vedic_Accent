#!/usr/bin/env python3
"""Train a BiLSTM accent model.

Examples:
  python train.py --config configs/bilstm_grammar_iast.json --seed 17
  python train.py --config configs/bilstm_grammar_iast.json --features case upos --seed 17
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from vedic_accent.data import DATA_DIR, build_vocabs, class_weights, collate, load_split
from vedic_accent.metrics import score_labels
from vedic_accent.model import ALL_FEATURES, BiLSTMAccentModel
from vedic_accent.predictor import BiLSTMPredictor, save_bilstm


def batches(records, size, shuffle):
    order = torch.randperm(len(records)).tolist() if shuffle else range(len(records))
    order = list(order)
    for start in range(0, len(order), size):
        yield [records[i] for i in order[start:start + size]]


def evaluate_folder(folder, records, script, device):
    predictor = BiLSTMPredictor(folder, device=device)
    return score_labels(records, predictor.predict_records(records), script)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="JSON file from configs/")
    parser.add_argument("--features", nargs="*", choices=ALL_FEATURES, help="override the grammar features of the config")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output", help="output folder (default: runs/<config name>_seed<seed>)")
    parser.add_argument("--limit", type=int, help="use only the first N verses of every split (quick check)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    script, hp = config["script"], config["training"]
    features = config["features"] if args.features is None else args.features
    epochs = args.epochs or hp["epochs"]
    output = Path(args.output or f"runs/{Path(args.config).stem}_seed{args.seed}")
    output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train, dev, test = (load_split(script, s, args.data_dir)[:args.limit] for s in ("train", "dev", "test"))
    vocabs = build_vocabs(train)
    model = BiLSTMAccentModel({k: len(v) for k, v in vocabs.items()}, features=features,
                              use_head=config["use_head"]).to(args.device)
    model_config = {"model": "bilstm", "script": script, "features": model.features,
                    "use_head": config["use_head"], "seed": args.seed}

    label_loss = nn.CrossEntropyLoss(weight=torch.tensor(class_weights(train, script), device=args.device), ignore_index=-100)
    word_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=hp["lr_decay_per_epoch"])

    best, waited, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        started, total, steps = time.time(), 0.0, 0
        model.train()
        for chunk in batches(train, hp["batch_size"], shuffle=True):
            batch = collate(chunk, vocabs, script, args.device)
            scores, word_scores = model(batch)
            loss = label_loss(scores.view(-1, scores.size(-1)), batch["labels"].view(-1))
            loss = loss + hp["word_loss_weight"] * word_loss(word_scores.view(-1, 2), batch["word_accented"].view(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), hp["max_grad_norm"])
            optimizer.step()
            total, steps = total + loss.item(), steps + 1
        scheduler.step()

        save_bilstm(output / "last", model, vocabs, model_config)
        dev_scores = evaluate_folder(output / "last", dev, script, args.device)
        history.append([epoch, total / steps, dev_scores["macro_f1"], dev_scores["word_accuracy"], dev_scores["der"]])
        print(f"epoch {epoch:2d}  loss {total / steps:.4f}  dev macro-F1 {dev_scores['macro_f1']:.4f}  "
              f"dev word accuracy {dev_scores['word_accuracy']:.4f}  {time.time() - started:.0f}s", flush=True)
        if dev_scores["macro_f1"] > best:
            best, waited = dev_scores["macro_f1"], 0
            save_bilstm(output / "best", model, vocabs, model_config)
        else:
            waited += 1
            if waited >= hp["patience"]:
                print(f"stopped: no better dev macro-F1 for {waited} epochs")
                break

    with open(output / "history.csv", "w", newline="") as f:
        csv.writer(f).writerows([["epoch", "train_loss", "dev_macro_f1", "dev_word_accuracy", "dev_der"]] + history)
    result = evaluate_folder(output / "best", test, script, args.device)
    (output / "test_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("test  " + "  ".join(f"{k} {result[k]:.4f}" for k in ("macro_f1", "unit_accuracy", "word_accuracy", "wer", "cer", "der")))


if __name__ == "__main__":
    main()
