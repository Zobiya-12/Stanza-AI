"""Fine-tune RoBERTa for multi-label poem theme classification.

Usage: python train.py path/to/cleaned_dataset.csv
Needs the poem_text and sub_theme columns.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (RobertaForSequenceClassification, RobertaTokenizerFast,
                          Trainer, TrainingArguments, set_seed)

from preprocess import clean_poem

LABELS = ["Friendship", "Life", "Love", "Nature", "Sadness", "War"]
MAX_LENGTH = 256
THRESHOLD = 0.5
OUTPUT_DIR = os.path.join("models", "roberta_poem_final_2")


def load_data(path):
    df = pd.read_csv(path)
    df["clean_text"] = df["poem_text"].apply(clean_poem)
    df = df[df["clean_text"] != ""].drop_duplicates("clean_text").reset_index(drop=True)

    themes = df["sub_theme"].fillna("").apply(
        lambda s: {t.strip().lower() for t in s.split(",") if t.strip()})
    unknown = set().union(*themes) - {x.lower() for x in LABELS} - {"misc"}
    if unknown:
        raise ValueError(f"Unknown themes in sub_theme: {unknown}")

    # Rows with no theme at all are unlabeled; "misc" means none of the six
    keep = themes.apply(bool)
    df, themes = df[keep], themes[keep]
    y = np.array([[float(x.lower() in t) for x in LABELS] for t in themes], dtype=np.float32)
    return df["clean_text"].tolist(), y


class PoemDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(texts, padding="max_length", truncation=True, max_length=MAX_LENGTH)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    set_seed(42)
    texts, y = load_data(sys.argv[1])

    # 70% train, 15% validation, 15% test
    x_train, x_rest, y_train, y_rest = train_test_split(texts, y, test_size=0.3, random_state=42)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.5, random_state=42)
    print(f"Train {len(x_train)} | Validation {len(x_val)} | Test {len(x_test)}")

    tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
    model = RobertaForSequenceClassification.from_pretrained(
        "roberta-base",
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
    )

    args = TrainingArguments(
        output_dir="checkpoints",
        num_train_epochs=4,
        learning_rate=2e-5,
        weight_decay=0.01,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        logging_steps=50,
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    trainer = Trainer(model=model, args=args,
                      train_dataset=PoemDataset(x_train, y_train, tokenizer))
    trainer.train()

    for name, xs, ys in [("Validation", x_val, y_val), ("Test", x_test, y_test)]:
        logits = trainer.predict(PoemDataset(xs, ys, tokenizer)).predictions
        preds = (torch.sigmoid(torch.tensor(logits)).numpy() >= THRESHOLD).astype(int)
        print(f"\n{name} micro-F1: {f1_score(ys, preds, average='micro', zero_division=0):.3f}")
        print(classification_report(ys, preds, target_names=LABELS, zero_division=0))

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    with open(os.path.join(OUTPUT_DIR, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(LABELS, f)
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
