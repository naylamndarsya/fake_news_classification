"""Bandingkan hasil kedua model -> results/comparison.csv, .md, dan .png

Jalankan:  python -m src.compare
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS_DIR


def main():
    rows = []
    for name in ("bilstm", "transformer", "distilbert", "ensemble"):
        p = RESULTS_DIR / f"{name}_metrics.json"
        if p.exists():
            m = json.loads(p.read_text())
            rows.append({
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-score": m["f1"],
                "Parameter (juta)": m.get("params_million"),
                "Latensi CPU (ms/artikel)": m.get("latency_ms_cpu"),
                "Waktu training (detik)": m.get("train_time_sec"),
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    (RESULTS_DIR / "comparison.md").write_text(df.round(4).to_markdown(index=False))
    print(df.round(4).to_string(index=False))

    ax = df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]].plot(
        kind="bar", figsize=(9, 4), rot=0, ylim=(max(0, df[["Accuracy", "F1-score"]].min().min() - 0.05), 1.0)
    )
    ax.set_title("Perbandingan model (test set)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "comparison.png", dpi=150)
    print("Tersimpan di", RESULTS_DIR)


if __name__ == "__main__":
    main()
