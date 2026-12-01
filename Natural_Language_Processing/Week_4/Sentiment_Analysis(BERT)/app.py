"""
Deployment: Gradio app
Run: python app.py
"""
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "model"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, attn_implementation="eager")
model.eval()

def predict(text):
    if not text.strip():
        return {}, []
    enc = tok(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    probs = torch.softmax(out.logits, dim=-1)[0]
    labels = {model.config.id2label[i]: float(probs[i]) for i in range(len(probs))}

    # CLS token ki attention (last layer, heads ka average) = rough token importance
    att = out.attentions[-1][0].mean(dim=0)[0]
    tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
    att = att / att.max()
    highlights = [(t, float(a)) for t, a in zip(tokens, att) if t not in ("[CLS]", "[SEP]")]
    return labels, highlights

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=5, label="Movie review likhein"),
    outputs=[gr.Label(label="Sentiment"), gr.HighlightedText(label="Attention-based token importance")],
    title="Sentiment Analysis with DistilBERT",
    description="Fine-tuned DistilBERT on IMDB. Review likhein aur sentiment dekhein.",
    examples=[["I loved this film, the story was moving and beautifully shot."],
              ["Terrible movie. Weak script and awful acting."]],
)

if __name__ == "__main__":
    demo.launch()
