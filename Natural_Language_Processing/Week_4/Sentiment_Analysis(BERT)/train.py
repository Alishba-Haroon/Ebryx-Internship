"""
Step 1-4: Preprocessing -> Tokenization/Embeddings -> Fine-tune DistilBERT -> Evaluation
Run: python train.py
"""
import re, json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

MODEL_NAME = "distilbert-base-uncased"
TRAIN_SIZE, TEST_SIZE = 500, 200   # chota subset taake CPU/Colab par jaldi chale; barha sakte hain
MAX_LEN = 256
OUT_DIR = "model"

# ---------- 1. Load data ----------
ds = load_dataset("stanfordnlp/imdb")
train = ds["train"].shuffle(seed=42).select(range(TRAIN_SIZE))
test = ds["test"].shuffle(seed=42).select(range(TEST_SIZE))

# ---------- 2. Preprocessing ----------
def clean(example):
    t = re.sub(r"<[^>]+>", " ", example["text"])   # HTML tags (<br />) hatao
    t = re.sub(r"\s+", " ", t).strip()
    example["text"] = t
    return example

train, test = train.map(clean), test.map(clean)

# ---------- 3. Tokenization (contextual embeddings model ke andar bante hain) ----------
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=MAX_LEN)

train_tok = train.map(tokenize, batched=True)
test_tok = test.map(tokenize, batched=True)

# ---------- 4. Model ----------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1},
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f1}

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=50,
    report_to="none",
)

trainer = Trainer(
    model=model, args=args,
    train_dataset=train_tok, eval_dataset=test_tok,
    data_collator=DataCollatorWithPadding(tok),
    compute_metrics=compute_metrics,
)

trainer.train()

# ---------- 5. Evaluation ----------
pred_out = trainer.predict(test_tok)
y_pred = np.argmax(pred_out.predictions, axis=-1)
y_true = pred_out.label_ids

report = classification_report(y_true, y_pred, target_names=["NEGATIVE", "POSITIVE"], output_dict=True)
print(classification_report(y_true, y_pred, target_names=["NEGATIVE", "POSITIVE"]))
json.dump(report, open("report.json", "w"), indent=2)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["NEG", "POS"], yticklabels=["NEG", "POS"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)

# ---------- 6. Save ----------
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"Model saved to ./{OUT_DIR}")
