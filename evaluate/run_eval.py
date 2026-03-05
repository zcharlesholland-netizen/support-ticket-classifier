import os
import json
import numpy as np
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.utils.data import DataLoader
import torch
import evaluate

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model", "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# ── Load label maps ───────────────────────────────────────────────────────────
with open(os.path.join(DATA_DIR, "label_maps.json")) as f:
    maps = json.load(f)

id2label = {int(k): v for k, v in maps["id2label"].items()}

# ── Load the fine-tuned model and tokenizer ───────────────────────────────────
print("Loading fine-tuned model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model.eval()  # puts model in inference mode — disables dropout

# ── Load the held-out test set ────────────────────────────────────────────────
print("Loading test dataset...")
raw_test = load_from_disk(os.path.join(DATA_DIR, "test"))
test_dataset = raw_test.with_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# ── Run inference on every test example ───────────────────────────────────────
print("Running inference on test set...\n")
all_predictions = []
all_labels = []

dataloader = DataLoader(test_dataset, batch_size=16)

with torch.no_grad():  # no gradient tracking needed for inference
    for batch in dataloader:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["label"]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)

        all_predictions.extend(predictions.numpy())
        all_labels.extend(labels.numpy())

# ── Compute metrics ───────────────────────────────────────────────────────────
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")

accuracy = accuracy_metric.compute(predictions=all_predictions, references=all_labels)
f1 = f1_metric.compute(predictions=all_predictions, references=all_labels, average="weighted")
precision = precision_metric.compute(predictions=all_predictions, references=all_labels, average="weighted")
recall = recall_metric.compute(predictions=all_predictions, references=all_labels, average="weighted")

# ── Print results ─────────────────────────────────────────────────────────────
print("=" * 50)
print("TEST SET EVALUATION RESULTS")
print("=" * 50)
print(f"Accuracy:  {accuracy['accuracy']:.4f}")
print(f"F1 Score:  {f1['f1']:.4f}")
print(f"Precision: {precision['precision']:.4f}")
print(f"Recall:    {recall['recall']:.4f}")
print("=" * 50)

# ── Per-class breakdown ───────────────────────────────────────────────────────
print("\nPER-CLASS BREAKDOWN:")
print("-" * 50)

for class_id in sorted(id2label.keys()):
    class_name = id2label[class_id]
    class_preds = [1 if p == class_id else 0 for p in all_predictions]
    class_labels = [1 if l == class_id else 0 for l in all_labels]

    tp = sum(p == 1 and l == 1 for p, l in zip(class_preds, class_labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(class_preds, class_labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(class_preds, class_labels))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_class = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    print(f"{class_name:<20} | Precision: {prec:.2f} | Recall: {rec:.2f} | F1: {f1_class:.2f}")