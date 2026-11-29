import os
import json
import torch
from transformers import RobertaForSequenceClassification, RobertaTokenizerFast
from preprocess import clean_poem

# -------------------------------
# DYNAMIC MODEL PATH
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "roberta_poem_final_2")

print("📁 Loading model directory:", MODEL_DIR)

# -------------------------------
# LOAD TOKENIZER & MODEL
# -------------------------------
tokenizer = RobertaTokenizerFast.from_pretrained(MODEL_DIR, local_files_only=True)
model = RobertaForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
model.eval()

# -------------------------------
# LOAD LABELS
# -------------------------------
labels_path = os.path.join(MODEL_DIR, "labels.json")
if not os.path.exists(labels_path):
    raise FileNotFoundError(f"labels.json missing at: {labels_path}")

with open(labels_path, "r", encoding="utf-8") as f:
    labels = json.load(f)

print("✅ Loaded labels:", labels)

# Stop early if the model and label list don't match
if len(labels) != model.config.num_labels:
    raise ValueError(
        f"labels.json has {len(labels)} labels, model has {model.config.num_labels}"
    )

# -------------------------------
# PREDICTION FUNCTION
# -------------------------------
def predict_theme(text):
    inputs = tokenizer(
        clean_poem(text),
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256  # same as training
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Multi-label: score each theme independently
    probs = torch.sigmoid(logits)[0]

    results = [
        {"label": labels[i], "probability": round(p.item() * 100, 2)}
        for i, p in enumerate(probs)
    ]

    main_idx = torch.argmax(probs).item()
    main_theme = labels[main_idx]

    results.sort(key=lambda r: r["probability"], reverse=True)

    return main_theme, results

# -------------------------------
# INTERACTIVE CLI TESTING
# -------------------------------
if __name__ == "__main__":
    print("\n📝 Enter your poem (type 'END' on a new line to finish):\n")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line.strip())

    paragraph = "\n".join(lines).strip()

    if not paragraph:
        print("⚠️ No text entered. Exiting.")
    else:
        main_theme, scores = predict_theme(paragraph)
        print("\n📊 Prediction Results:")
        for item in scores:
            print(f"  {item['label']}: {item['probability']}%")
        print(f"\n🎯 MAIN THEME: {main_theme}")