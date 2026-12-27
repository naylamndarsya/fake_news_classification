import numpy as np
import torch


class DistilBertPredictor:
    """Dipakai oleh web app. `source` = folder lokal ATAU repo id Hugging Face."""

    def __init__(self, source, max_len=256, device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, texts, batch_size=16):
        probs = []
        texts = list(texts)
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                max_length=self.max_len,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            probs.append(torch.softmax(self.model(**enc).logits, dim=1).cpu().numpy())
        return np.concatenate(probs) if probs else np.zeros((0, 2))
