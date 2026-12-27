"""Peningkatan akurasi: ENSEMBLE soft-voting (rata-rata probabilitas) dari model yang sudah dilatih.

Jalankan setelah semua model dilatih:  python -m src.ensemble
Uji cepat:                             python -m src.ensemble --sample 500
"""
import argparse

import numpy as np

from .config import BERT_MAX_LEN, DISTILBERT_SOURCE, MODELS_DIR, SEED
from .data import load_splits
from .distilbert_model import DistilBertPredictor
from .scratch_models import ScratchPredictor
from .utils import save_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="pakai N data test saja (uji cepat)")
    args = ap.parse_args()

    _, _, test = load_splits()
    if args.sample:
        test = test.sample(min(args.sample, len(test)), random_state=SEED)
    texts, y = test["content"].tolist(), test["label"].values

    predictors = {}
    for key in ("bilstm", "transformer"):
        if (MODELS_DIR / key / "model.pt").exists():
            predictors[key] = ScratchPredictor(MODELS_DIR / key)
    if (MODELS_DIR / "distilbert").exists():
        predictors["distilbert"] = DistilBertPredictor(DISTILBERT_SOURCE, BERT_MAX_LEN)
    if len(predictors) < 2:
        raise SystemExit("Butuh minimal 2 model terlatih untuk ensemble.")
    print("Model dalam ensemble:", list(predictors))

    probs = []
    for name, p in predictors.items():
        pr = p.predict_proba(texts)
        print(f"  {name}: akurasi {(pr.argmax(1) == y).mean():.4f}")
        probs.append(pr)
    y_pred = np.mean(probs, axis=0).argmax(1)

    m = save_results("ensemble", y, y_pred, extra={"members": list(predictors)})
    print(f"\nENSEMBLE  acc {m['accuracy']:.4f} | prec {m['precision']:.4f} | rec {m['recall']:.4f} | f1 {m['f1']:.4f}")


if __name__ == "__main__":
    main()
