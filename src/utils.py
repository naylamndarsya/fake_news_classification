import json
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import LABEL_NAMES, RESULTS_DIR


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_metrics_dict(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
    }


def save_results(name, y_true, y_pred, history=None, extra=None):
    """Simpan metrik (json), confusion matrix (png), dan kurva training (png)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    names = [LABEL_NAMES[0], LABEL_NAMES[1]]

    metrics = compute_metrics_dict(y_true, y_pred)
    metrics["report"] = classification_report(
        y_true, y_pred, target_names=names, output_dict=True, zero_division=0
    )
    if extra:
        metrics.update(extra)
    with open(RESULTS_DIR / f"{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # kurva training
    if history:
        loss_keys = [k for k in history if "loss" in k]
        met_keys = [k for k in history if "loss" not in k]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for k in loss_keys:
            axes[0].plot(range(1, len(history[k]) + 1), history[k], marker="o", label=k)
        axes[0].set_title("Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        for k in met_keys:
            axes[1].plot(range(1, len(history[k]) + 1), history[k], marker="o", label=k)
        axes[1].set_title("Metrik validasi")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / f"{name}_training_curves.png", dpi=150)
        plt.close(fig)

    return metrics


def measure_latency(predictor, texts, n=50, warmup=3):
    """Rata-rata waktu inferensi per artikel (ms), satu artikel per panggilan."""
    texts = list(texts)[: n + warmup]
    for t in texts[:warmup]:
        predictor.predict_proba([t])
    start = time.perf_counter()
    for t in texts[warmup:]:
        predictor.predict_proba([t])
    return (time.perf_counter() - start) / max(len(texts) - warmup, 1) * 1000
