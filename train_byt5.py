#!/usr/bin/env python3
"""Fine-tune a ByT5 model to write the accented verse from the unaccented verse.

Examples:
  python train_byt5.py --script iast --output runs/byt5_sanskrit_iast
  python train_byt5.py --script deva --batch-size 8 --output runs/byt5_sanskrit_deva
  python train_byt5.py --script iast --lora --learning-rate 3e-4 --output runs/byt5_sanskrit_lora_iast
"""
import argparse
import json
from pathlib import Path

import numpy as np
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)

from vedic_accent.data import DATA_DIR, load_split
from vedic_accent.metrics import score_text

MAX_LENGTH = {"iast": 320, "deva": 640}     # bytes; no verse is cut


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", choices=("iast", "deva"), required=True)
    parser.add_argument("--model", default="buddhist-nlp/byt5-sanskrit")
    parser.add_argument("--lora", action="store_true", help="train LoRA adapters (r=32, alpha=64) instead of all weights")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, help="use only the first N verses of every split (quick check)")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    if args.lora:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=32, lora_alpha=64,
                                                 lora_dropout=0.1, target_modules=["q", "v"]))
        model.print_trainable_parameters()

    max_length = MAX_LENGTH[args.script]
    splits = {s: load_split(args.script, s, args.data_dir)[:args.limit] for s in ("train", "dev", "test")}

    def encode(record):
        item = tokenizer(record["text_unaccented"], max_length=max_length, truncation=True)
        item["labels"] = tokenizer(text_target=record["text_accented"], max_length=max_length, truncation=True)["input_ids"]
        return item

    encoded = {s: [encode(r) for r in records] for s, records in splits.items()}

    def decode(ids):
        ids = ids[0] if isinstance(ids, tuple) else ids
        return tokenizer.batch_decode(np.where(ids != -100, ids, tokenizer.pad_token_id), skip_special_tokens=True)

    def compute_metrics(output):
        result = score_text(decode(output.label_ids), decode(output.predictions), args.script)
        return {k: result[k] for k in ("macro_f1", "word_accuracy", "wer", "cer", "der")}

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs, learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            warmup_steps=0.1, weight_decay=0.01, logging_steps=50, seed=args.seed,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
            metric_for_best_model="der", greater_is_better=False,
            predict_with_generate=True, generation_max_length=max_length, report_to="none"),
        train_dataset=encoded["train"], eval_dataset=encoded["dev"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model), compute_metrics=compute_metrics)
    trainer.train()

    output = Path(args.output)
    trainer.save_model(str(output / "best"))
    tokenizer.save_pretrained(str(output / "best"))
    texts = decode(trainer.predict(encoded["test"]).predictions)
    (output / "test_predictions.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    result = score_text([r["text_accented"] for r in splits["test"]], texts, args.script)
    (output / "test_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("test  " + "  ".join(f"{k} {result[k]:.4f}" for k in ("macro_f1", "unit_accuracy", "word_accuracy", "wer", "cer", "der")))


if __name__ == "__main__":
    main()
