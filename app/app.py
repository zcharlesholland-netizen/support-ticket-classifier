import os
import json
import torch
import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ── Config ────────────────────────────────────────────────────────────────────
# Loads your fine-tuned model directly from the Hugging Face Hub
# This means the Gradio app works anywhere — no local model files needed
HF_MODEL_ID = "ZCharles19/support-ticket-classifier"

# ── Load model and tokenizer from Hub ────────────────────────────────────────
print("Loading model from Hugging Face Hub...")
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID)
model.eval()

# Label descriptions shown in the UI
LABEL_DESCRIPTIONS = {
    "billing_issue":    "💳 Billing Issue — Payment, invoice, or refund related",
    "high_priority":    "🚨 High Priority — Urgent issue requiring immediate attention",
    "feature_request":  "💡 Feature Request — Product feedback or new feature ask",
    "general_inquiry":  "💬 General Inquiry — General question or information request",
}

# ── Classify function ─────────────────────────────────────────────────────────
def classify_ticket(text):
    if not text or not text.strip():
        return "Please enter a support ticket to classify."

    # Tokenize the input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding="max_length"
    )

    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Convert logits to probabilities
    probs = torch.softmax(logits, dim=-1)[0]
    predicted_id = torch.argmax(probs).item()
    predicted_label = model.config.id2label[predicted_id]
    confidence = probs[predicted_id].item()

    # Build result string
    description = LABEL_DESCRIPTIONS.get(predicted_label, predicted_label)
    result = f"**{description}**\n\nConfidence: {confidence:.1%}\n\n---\n\n"

    # Show all scores
    result += "**All category scores:**\n"
    scores = [(model.config.id2label[i], probs[i].item()) for i in range(len(probs))]
    scores.sort(key=lambda x: x[1], reverse=True)
    for label, score in scores:
        bar = "█" * int(score * 20)
        result += f"`{label:<20}` {bar} {score:.1%}\n"

    return result

# ── Example tickets ───────────────────────────────────────────────────────────
examples = [
    ["I was charged twice for my subscription this month"],
    ["Our entire platform is down and we go live with a client in 2 hours"],
    ["Would love to see a Slack integration added to the platform"],
    ["How do I reset my password?"],
    ["This is urgent — all API calls are returning 500 errors"],
    ["Can you add dark mode to the dashboard?"],
    ["My refund was never processed after 2 weeks"],
    ["What file formats do you support for data import?"],
]

# ── Build Gradio UI ───────────────────────────────────────────────────────────
with gr.Blocks(theme=gr.themes.Soft(), title="Support Ticket Classifier") as demo:

    gr.Markdown("""
    # 🎫 Support Ticket Classifier
    **Fine-tuned DistilBERT model** trained to categorize customer support tickets by intent.

    Paste any support ticket below and the model will classify it into one of four categories:
    `billing_issue` · `high_priority` · `feature_request` · `general_inquiry`

    ---
    """)

    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="Support Ticket Text",
                placeholder="e.g. My payment failed three times and I need a refund...",
                lines=4
            )
            classify_btn = gr.Button("Classify Ticket", variant="primary")

        with gr.Column(scale=1):
            output = gr.Markdown(label="Classification Result")

    gr.Examples(
        examples=examples,
        inputs=input_text,
        label="Try these example tickets"
    )

    gr.Markdown("""
    ---
    **Model:** `ZCharles19/support-ticket-classifier` · **Base:** DistilBERT · **Accuracy:** 88.9% · **F1:** 0.89
    """)

    classify_btn.click(
        fn=classify_ticket,
        inputs=input_text,
        outputs=output
    )

    input_text.submit(
        fn=classify_ticket,
        inputs=input_text,
        outputs=output
    )

if __name__ == "__main__":
    demo.launch()