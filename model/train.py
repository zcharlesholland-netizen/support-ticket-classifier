import os
import json
import numpy as np
from datasets import load_from_disk
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)
import evaluate
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()

# Login to Hugging Face Hub so we can push the model later
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "results")
HF_USERNAME = "ZCharles19"  # Your Hugging Face username
REPO_NAME = "support-ticket-classifier"

# ── Load label maps ───────────────────────────────────────────────────────────
with open(os.path.join(DATA_DIR, "label_maps.json")) as f:
    maps = json.load(f)

label2id = maps["label2id"]
id2label = {int(k): v for k, v in maps["id2label"].items()}

NUM_LABELS = len(label2id)

# ── Load processed datasets ───────────────────────────────────────────────────
print("Loading datasets...")
train_dataset = load_from_disk(os.path.join(DATA_DIR, "train"))
val_dataset = load_from_disk(os.path.join(DATA_DIR, "val"))

print(f"Train size: {len(train_dataset)} | Val size: {len(val_dataset)}")

# ── Load model with classification head ───────────────────────────────────────
# AutoModelForSequenceClassification loads DistilBERT AND adds the
# classification head automatically. The head is randomly initialized.
# num_labels tells it how many output categories to create.
print("\nLoading model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id
)

# ── Load tokenizer ────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ── Define evaluation metrics ─────────────────────────────────────────────────
# This function runs after each epoch on the validation set
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # logits = raw scores for each class, one row per example
    # argmax picks the highest scoring class as the prediction
    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_metric.compute(
        predictions=predictions,
        references=labels
    )
    f1 = f1_metric.compute(
        predictions=predictions,
        references=labels,
        average="weighted"  # accounts for class imbalance
    )
    return {
        "accuracy": accuracy["accuracy"],
        "f1": f1["f1"]
    }

# ── Training arguments ────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    # How long to train
    num_train_epochs=4,

    # Batch sizes — how many examples per weight update
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,

    # Learning rate — small to preserve pre-trained weights
    learning_rate=2e-5,
    weight_decay=0.01,  # regularization — prevents overfitting

    # Evaluate on validation set after every epoch
    eval_strategy="epoch",
    save_strategy="epoch",

    # Keep only the best performing checkpoint
    load_best_model_at_end=True,
    metric_for_best_model="f1",

    # Logging
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=10,

    # Push to Hub after training
    push_to_hub=True,
    hub_model_id=f"{HF_USERNAME}/{REPO_NAME}",

    report_to="none"  # disables wandb/other experiment trackers
)

# ── Build the Trainer ─────────────────────────────────────────────────────────
# The Trainer connects everything together:
# model + data + tokenizer + training config + metrics
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("\nStarting fine-tuning...")
print("You will see loss drop after each logging step.")
print("You will see accuracy and F1 reported after each epoch.\n")

trainer.train()

# ── Save locally ──────────────────────────────────────────────────────────────
print("\nSaving model locally...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# ── Push to Hugging Face Hub ──────────────────────────────────────────────────
print("\nPushing to Hugging Face Hub...")
trainer.push_to_hub()

print(f"\nDone. Model live at: https://huggingface.co/{HF_USERNAME}/{REPO_NAME}")