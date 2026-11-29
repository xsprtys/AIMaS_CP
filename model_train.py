import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

CSV_PATH = "test.csv"
LABELS_PATH = "solution.csv"
ID_COLUMN = "id"
TEXT_COLUMN = "content"
EXCLUDE_LABEL_COLUMNS = ["Usage"]
MODEL_NAME = "FacebookAI/xlm-roberta-base"
OUTPUT_DIR = "./propaganda_classifier"
MAX_LENGTH = 256
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
EPOCHS = 8
LEARNING_RATE = 2e-5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

def load_and_prepare_data(csv_path: str, labels_path: str, id_column: str, exclude_columns=None):
    texts_df = pd.read_csv(csv_path)
    labels_df = pd.read_csv(labels_path)

    if id_column not in texts_df.columns:
        raise ValueError(
            f"Колонку '{id_column}' не знайдено. "
            f"Доступні колонки {list(texts_df.columns)}. "
        )

    if id_column not in labels_df.columns:
        raise ValueError(
            f"Колонку '{id_column}' не знайдено. "
            f"Доступні колонки {list(labels_df.columns)}. "
        )

    df = texts_df.merge(labels_df, on=id_column, how="inner", validate="one_to_one")

    dropped = len(texts_df) - len(df)
    if dropped > 0:
        print(
            f"УВАГА: {dropped} рядків з  {csv_path} не знайдено в {labels_path}"
            f"по колонці {id_column} і були відкинуті. Перевірте співпадіння ID"
        )
    exclude_columns = exclude_columns or []

    label_columns = [c for c in labels_df.columns if c != id_column and c not in exclude_columns]
    if not label_columns:
            raise ValueError(
                f"В {labels_path} не знайдено ні однієї колонки з мітками"
                f"крім  '{id_column}'. Перевірте формат файлу."
            )
    print(f"Знайдено {len(label_columns)} класів маніпуляції: {label_columns}")
    print(f"Розподілення по класам: ")
    print((df[label_columns].mean().sort_values(ascending=False) * 100).round(1))

    texts = df[TEXT_COLUMN].astype(str).tolist()
    labels = df[label_columns].values.astype(np.float32)

    return texts, labels, label_columns

class Propaganda_Dataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_lenght):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_lenght

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc =  self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


def compute_metrics_builder(label_columns):
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            probs = 1 / (1 + np.exp(-logits))
            preds = (probs > 0.5).astype(int)

            metrics = {
                "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
                "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
            }

            aucs = []

            for i, name in enumerate(label_columns):
                if len(np.unique(labels[:, i])) > 1:
                    auc = roc_auc_score(labels[:, i], probs[:, i])
                    aucs.append(auc)
            if aucs:
                metrics["roc_auc_mean"] = float(np.mean(aucs))

            return metrics

        return compute_metrics

def tune_threshholds(prob, true_labels, label_columns):

    threshholds = {}
    for i, name in enumerate(label_columns):
        y_true = true_labels[:, i]
        y_prob = prob[:, i]

        if len(np.unique(y_true)) < 2:
            threshholds[name] = 0.5
            continue

        precision, recall, thresh = precision_recall_curve(y_true, y_prob)
        f1_scores = 2 *precision * recall / (precision + recall + 1e-8)
        best_idx = np.argmax(f1_scores[:-1]) if len(thresh) > 0 else 0
        threshholds[name] = float(thresh[best_idx]) if len(thresh) > 0 else 0.5

    return threshholds

def main():
    texts, labels, label_columns = load_and_prepare_data(
        CSV_PATH, LABELS_PATH, ID_COLUMN, EXCLUDE_LABEL_COLUMNS
    )



    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.3, random_state=SEED
    )

    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=SEED
    )

    print(f"Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels = len(label_columns),
        problem_type = "multi_label_classification",
    )

    print("CUDA available:", torch.cuda.is_available())

    train_ds=Propaganda_Dataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_ds = Propaganda_Dataset(val_texts, val_labels, tokenizer, MAX_LENGTH)
    test_ds = Propaganda_Dataset(test_texts, test_labels, tokenizer, MAX_LENGTH)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        gradient_checkpointing=True,
        fp16=True,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        logging_steps=50,
        save_total_limit=2,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics_builder(label_columns),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()


    val_preds = trainer.predict(val_ds)
    val_probs = 1 / (1 + np.exp(-val_preds.predictions))
    threshholds = tune_threshholds(val_probs, val_labels, label_columns)
    print("\nПідібранні порогові значення по класам: ")
    for name, t in threshholds.items():
        print(f"{name}: {t: .3f}")

    test_preds = trainer.predict(test_ds)
    test_probs = 1 / (1 + np.exp(-test_preds.predictions))
    thresh_array = np.array([threshholds[name] for name in label_columns])
    test_preds_labels = (test_probs > thresh_array).astype(int)

    print("\nРезультати на тестовій вибірці):")
    print(f"  F1 micro: {f1_score(test_labels, test_preds_labels, average='micro', zero_division=0):.3f}")
    print(f"  F1 macro: {f1_score(test_labels, test_preds_labels, average='macro', zero_division=0):.3f}")
    print("\nF1 по кожному класу:")
    per_class_f1 = f1_score(test_labels, test_preds_labels, average=None, zero_division=0)
    for name, f1 in zip(label_columns, per_class_f1):
        print(f"  {name}: {f1:.3f}")

    trainer.save_model(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
    with open(f"{OUTPUT_DIR}/final/label_columns.json", "w", encoding="utf-8") as f:
        json.dump(label_columns, f, ensure_ascii=False, indent=2)
    with open(f"{OUTPUT_DIR}/final/threshholds.json", "w", encoding="utf-8") as f:
        json.dump(threshholds, f, ensure_ascii=False, indent=2)

    print(f"\nМодель сохранена в {OUTPUT_DIR}/final")


def predict(text: str, model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    with open(os.path.join(model_dir, "label_columns.json"), "r", encoding="utf-8") as f:
        label_columns = json.load(f)
    with open(os.path.join(model_dir, "threshholds.json"), "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    input = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        logits = model(**input).logits
    probs = torch.sigmoid(logits).numpy()[0]

    results = {}
    for name, prob in zip(label_columns, probs):
        results[name] = {
            "probability": float(prob),
            "detected": bool(prob > thresholds[name]),
        }
    return results


if __name__ == "__main__":
    main()