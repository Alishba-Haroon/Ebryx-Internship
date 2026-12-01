# Sentiment Analysis with DistilBERT (NLP Capstone)

End-to-end NLP pipeline: preprocessing -> tokenization/embeddings -> fine-tuning -> evaluation -> explainability -> deployment.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python train.py     # fine-tune + evaluate, saves ./model, report.json, confusion_matrix.png
python explain.py   # SHAP html + attention heatmap
python app.py       # Gradio demo
```

## Pipeline
1. **Preprocessing**: HTML tag removal, whitespace cleanup
2. **Embeddings**: DistilBERT contextual embeddings (subword tokenizer + self-attention)
3. **Model**: DistilBERT + classification head, fine-tuned 2 epochs
4. **Evaluation**: accuracy, precision, recall, F1, confusion matrix
5. **Explainability**: SHAP token contributions, attention heatmap
6. **Deployment**: Gradio web app

## Results
(Apni run ke baad report.json se numbers yahan likhein)
# Sentiment_Analysis-BERT-
