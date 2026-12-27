"""Ambil contoh berita dari test set untuk game 'Tebak dulu' di web.

    python -m src.make_game_samples

Hasilnya assets/game_samples.csv (kecil, ikut di-commit ke GitHub).
Teks dipotong ~600 karakter; model dan pemain sama-sama membaca potongan itu.
"""
import re

import pandas as pd

from src.config import DATA_DIR, ROOT, SEED

PER_LABEL = 20
MAX_CHARS = 600


def cut(text: str) -> str:
    text = " ".join(str(text).split())
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS].rsplit(" ", 1)[0] + "..."


def main():
    df = pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False)
    df["content"] = df["content"].astype(str)
    df = df[df["content"].str.len().between(350, 3000)]
    df = df[~df["content"].str.contains(r"https?://|\bRT @", flags=re.I, regex=True)]
    parts = [g.sample(min(PER_LABEL, len(g)), random_state=SEED) for _, g in df.groupby("label")]
    out = pd.concat(parts).sample(frac=1, random_state=SEED)
    out["content"] = out["content"].map(cut)
    path = ROOT / "assets" / "game_samples.csv"
    path.parent.mkdir(exist_ok=True)
    out[["content", "label"]].to_csv(path, index=False)
    print(f"Tersimpan {len(out)} contoh ke {path}")


if __name__ == "__main__":
    main()
