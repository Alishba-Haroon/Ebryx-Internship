"""
Explainability: SHAP (token importance) + Attention heatmap
Run: python explain.py   (train.py ke baad)
"""
import torch, shap
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

MODEL_DIR = "model"
texts = [
    "This movie was absolutely fantastic, the acting was brilliant!",
    "What a waste of time. The plot was boring and the acting was terrible.",
]

# ---------- SHAP ----------
pipe = pipeline("text-classification", model=MODEL_DIR, tokenizer=MODEL_DIR, top_k=None, truncation=True)
explainer = shap.Explainer(pipe)
shap_values = explainer(texts)
html = shap.plots.text(shap_values, display=False)
open("shap_explanation.html", "w", encoding="utf-8").write(html)
print("Saved shap_explanation.html (browser me kholen)")

# ---------- Attention visualization ----------
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, attn_implementation="eager")
model.eval()

text = texts[0]
enc = tok(text, return_tensors="pt")
with torch.no_grad():
    out = model(**enc, output_attentions=True)

tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
att = out.attentions[-1][0].mean(dim=0).numpy()   # last layer, heads ka average -> (seq, seq)

plt.figure(figsize=(8, 7))
plt.imshow(att, cmap="viridis")
plt.xticks(range(len(tokens)), tokens, rotation=90)
plt.yticks(range(len(tokens)), tokens)
plt.title("Attention (last layer, avg of heads)")
plt.colorbar(); plt.tight_layout()
plt.savefig("attention_heatmap.png", dpi=150)
print("Saved attention_heatmap.png")
