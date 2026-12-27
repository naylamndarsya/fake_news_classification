"""Tiga arsitektur yang dilatih dari nol (tanpa pretrained): BiLSTM, BiGRU, Transformer."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

TOKEN_RE = re.compile(r"[a-z0-9']+")
PAD, UNK = 0, 1

# nama arsitektur -> nama file hasil / label di aplikasi
RESULT_NAMES = {"lstm": "bilstm", "gru": "bigru", "transformer": "transformer"}


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts, max_size=30000, min_freq=2):
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    itos = ["<pad>", "<unk>"] + [w for w, f in counter.most_common(max_size - 2) if f >= min_freq]
    return {w: i for i, w in enumerate(itos)}


def encode(texts, vocab, max_len):
    arr = torch.zeros(len(texts), max_len, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, UNK) for w in tokenize(t)[:max_len]]
        if ids:
            arr[i, : len(ids)] = torch.tensor(ids)
    return arr


class RNNClassifier(nn.Module):
    """Bidirectional LSTM atau GRU + max-pooling."""

    def __init__(self, arch, vocab_size, emb_dim=128, hidden=128, dropout=0.4, **_):
        super().__init__()
        rnn_cls = nn.LSTM if arch == "lstm" else nn.GRU
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.rnn = rnn_cls(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, 2)

    def forward(self, x):
        mask = (x != PAD).unsqueeze(-1)  # (B, L, 1)
        lengths = (x != PAD).sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(self.embedding(x), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        out = out.masked_fill(~mask, -1e9)
        pooled = out.max(dim=1).values
        pooled = torch.where(mask.any(dim=1), pooled, torch.zeros_like(pooled))
        return self.fc(self.dropout(pooled))


class TransformerClassifier(nn.Module):
    """Transformer encoder kecil (dari nol) + mean-pooling."""

    def __init__(self, vocab_size, max_len, d_model=128, nhead=4, ff=256, layers=2, dropout=0.2, **_):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=ff, dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 2)

    def forward(self, x):
        pad = x == PAD
        pad_for_attn = pad.clone()
        pad_for_attn[:, 0] = False  # hindari baris yang seluruhnya ter-mask (NaN)
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.dropout(self.embedding(x) + self.pos(pos))
        h = self.norm(self.encoder(h, src_key_padding_mask=pad_for_attn))
        m = (~pad).unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.fc(self.dropout(pooled))


def build_model(arch, vocab_size, max_len, **cfg):
    if arch in ("lstm", "gru"):
        return RNNClassifier(arch, vocab_size, **cfg)
    if arch == "transformer":
        return TransformerClassifier(vocab_size, max_len, **cfg)
    raise ValueError(arch)


DEFAULT_CFG = {
    "lstm": {"emb_dim": 128, "hidden": 128, "dropout": 0.4},
    "gru": {"emb_dim": 128, "hidden": 128, "dropout": 0.4},
    "transformer": {"d_model": 128, "nhead": 4, "ff": 256, "layers": 2, "dropout": 0.2},
}


class ScratchPredictor:
    """Dipakai web app & pengukuran latensi: muat model + vocab dari folder hasil training."""

    def __init__(self, model_dir, device=None):
        model_dir = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        meta = json.loads((model_dir / "meta.json").read_text())
        self.vocab = json.loads((model_dir / "vocab.json").read_text())
        self.max_len = meta["max_len"]
        self.model = build_model(meta["arch"], len(self.vocab), self.max_len, **meta["cfg"])
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location=self.device))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, texts, batch_size=64):
        texts = list(texts)
        probs = []
        for i in range(0, len(texts), batch_size):
            x = encode(texts[i : i + batch_size], self.vocab, self.max_len).to(self.device)
            probs.append(torch.softmax(self.model(x), dim=1).cpu().numpy())
        return np.concatenate(probs) if probs else np.zeros((0, 2))
