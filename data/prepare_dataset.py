import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
import os

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
DATA_PATH = os.path.join(os.path.dirname(__file__), "tickets.csv")
MAX_LENGTH = 128  # Max tokens per input — 128 is plenty for short tickets

# ── Step 1: Load the raw CSV ─────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

# Map string labels to integers — models need numbers, not strings
label2id = {
    "billing_issue": 0,
    "high_priority": 1,
    "feature_request": 2,
    "general_inquiry": 3
}
id2label = {v: k for k, v in label2id.items()}  # reverse map for later

df["label"] = df["label"].map(label2id)
print(f"Dataset loaded: {len(df)} examples")
print(f"Label distribution:\n{df['label'].value_counts()}")

# ── Step 2: Split BEFORE tokenizing (prevents data leakage) ──────────────────
print("\nSplitting dataset...")
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df["label"])
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["label"])

print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")

# ── Step 3: Convert to Hugging Face Dataset objects ───────────────────────────
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))
test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

# ── Step 4: Load the tokenizer ───────────────────────────────────────────────
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ── Step 5: Tokenize each split separately ───────────────────────────────────
def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",   # pad short sequences to MAX_LENGTH
        truncation=True,         # cut sequences longer than MAX_LENGTH
        max_length=MAX_LENGTH
    )

print("Tokenizing...")
train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# ── Step 6: Set format for PyTorch ───────────────────────────────────────────
columns = ["input_ids", "attention_mask", "label"]
train_dataset.set_format(type="torch", columns=columns)
val_dataset.set_format(type="torch", columns=columns)
test_dataset.set_format(type="torch", columns=columns)

print("\nDataset preparation complete.")
print(f"Sample tokenized input: {train_dataset[0]}")

# ── Step 7: Save for use by training script ───────────────────────────────────
train_dataset.save_to_disk(os.path.join(os.path.dirname(__file__), "train"))
val_dataset.save_to_disk(os.path.join(os.path.dirname(__file__), "val"))
test_dataset.save_to_disk(os.path.join(os.path.dirname(__file__), "test"))

print("\nSaved train/val/test splits to data/")

# Save label maps for use during inference
import json
with open(os.path.join(os.path.dirname(__file__), "label_maps.json"), "w") as f:
    json.dump({"label2id": label2id, "id2label": id2label}, f)

print("Saved label maps to data/label_maps.json")