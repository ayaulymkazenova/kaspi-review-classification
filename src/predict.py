"""Demo: prediction for a new review.

  python src/predict.py --model_dir results/models/tf_len128_full_s42 "Маломерит, свой размер тесный"
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))


def predict_texts(model_dir, texts):
    if os.path.exists(os.path.join(model_dir, "vocab.json")):        # LSTM
        from train_lstm import LSTMClassifier, encode
        with open(os.path.join(model_dir, "vocab.json"), encoding="utf-8") as f:
            meta = json.load(f)
        model = LSTMClassifier(len(meta["vocab"]), len(meta["labels"]))
        model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu"))
        model.eval()
        ids, lengths = encode(texts, meta["vocab"], meta["max_len"])
        with torch.no_grad():
            probs = torch.softmax(model(ids, lengths), 1)
        labels = meta["labels"]
    else:                                                               # Transformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        enc = tok(list(texts), truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, 1)
        labels = [model.config.id2label[i] for i in range(probs.shape[1])]
    results = []
    for text, pr in zip(texts, probs):
        top = int(pr.argmax())
        results.append((text, labels[top], float(pr[top])))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("texts", nargs="+")
    a = ap.parse_args()
    for text, label, conf in predict_texts(a.model_dir, a.texts):
        print(f"{label:12s} {conf:.3f}  {text}")
