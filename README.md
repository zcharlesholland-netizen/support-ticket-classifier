# Support Ticket Classifier

A fine-tuned DistilBERT model that classifies customer support tickets by intent. Built to demonstrate model-level AI engineering — fine-tuning, evaluation, and deployment — as a complement to orchestration and automation work.

**Live demo:** https://huggingface.co/spaces/ZCharles19/support-ticket-classifier  
**Model on Hub:** https://huggingface.co/ZCharles19/support-ticket-classifier

---

## What It Does

Takes a raw support ticket as input and returns one of four categories:

| Category | Description |
|---|---|
| `billing_issue` | Payment failures, invoice questions, refund requests |
| `high_priority` | Urgent issues, outages, go-live blockers |
| `feature_request` | New feature asks, product feedback |
| `general_inquiry` | Account questions, how-to, general information |

---

## Model

- **Base model:** `distilbert-base-uncased` (66M parameters)
- **Fine-tuning approach:** Sequence classification head added on top of pre-trained DistilBERT, fine-tuned on labeled support ticket data
- **Training:** 4 epochs, learning rate 2e-5, batch size 16, CPU only
- **Training time:** ~75 seconds on CPU

---

## Dataset

- 120 labeled support tickets across 4 categories (30 per category)
- Split: 84 train / 18 validation / 18 test
- Stratified split to ensure balanced category representation across all sets
- Tokenized using DistilBERT tokenizer with max length 128

---

## Evaluation Results

Evaluated on 18 held-out test examples never seen during training or validation.

```
Accuracy:  0.8889
F1 Score:  0.8938
Precision: 0.9259
Recall:    0.8889
```

**Per-class breakdown:**

| Category | Precision | Recall | F1 |
|---|---|---|---|
| billing_issue | 1.00 | 0.80 | 0.89 |
| high_priority | 1.00 | 1.00 | 1.00 |
| feature_request | 1.00 | 0.80 | 0.89 |
| general_inquiry | 0.67 | 1.00 | 0.80 |

`high_priority` achieves perfect F1 — urgent language patterns are highly distinctive. `general_inquiry` shows lower precision as the catch-all category, which is expected and would improve with more diverse training examples.

---

## Project Structure

```
support-ticket-classifier/
├── data/
│   ├── tickets.csv              # Labeled dataset
│   └── prepare_dataset.py       # Load, split, tokenize
├── model/
│   └── train.py                 # Fine-tuning script
├── evaluate/
│   └── run_eval.py              # Evaluation on held-out test set
├── app/
│   └── app.py                   # Gradio web interface
├── space_requirements.txt       # Dependencies for HF Spaces deployment
├── requirements.txt             # Full local environment
└── README.md
```

---

## How to Run Locally

```bash
git clone https://github.com/ZCharles19/support-ticket-classifier
cd support-ticket-classifier
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Prepare dataset
python data/prepare_dataset.py

# Fine-tune the model
python model/train.py

# Evaluate on test set
python evaluate/run_eval.py

# Launch Gradio app
python app/app.py
```

---

## Using the Model Directly

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="ZCharles19/support-ticket-classifier"
)

result = classifier("Our entire system is down and we go live in one hour")
print(result)
# [{'label': 'high_priority', 'score': 0.98}]
```

---

## Integration With Automation Pipelines

This classifier is designed to slot into automation workflows as a routing component:

**n8n:** HTTP Request node pointing at the Gradio API endpoint — incoming ticket gets classified, Switch node routes to the correct team queue.

**LangChain:** Wrap as a custom tool in a support triage agent — model handles fast deterministic classification, LLM handles edge cases requiring reasoning.

**Direct API:** Any Python service can load the model from the Hub with two lines and run local inference at zero per-call cost.

---

## Why This Approach vs GPT Classification

| Factor | GPT via API | Fine-tuned DistilBERT |
|---|---|---|
| Cost at scale | Per-token billing | Zero per inference |
| Data privacy | Data leaves environment | Runs fully local |
| Latency | ~500ms API round trip | ~50ms local inference |
| Consistency | Prompt-dependent | Deterministic |
| Customization | Prompt engineering only | Retrain on new data |

---

## Tech Stack

Python 3.11 · Hugging Face Transformers · PyTorch · Hugging Face Datasets · Evaluate · Gradio · Hugging Face Hub