"""Load, bersihkan, dan split dataset WELFake.

Jalankan:  python -m src.data
Letakkan file WELFake_Dataset.csv di folder data/ terlebih dahulu.
"""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, DATA_RAW, LABEL_NAMES, SEED

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = URL_RE.sub(" ", s)
    s = HTML_RE.sub(" ", s)
    return SPACE_RE.sub(" ", s).strip()


def prepare():
    df = pd.read_csv(DATA_RAW)
    print(f"[1] Data mentah           : {df.shape[0]:,} baris, kolom = {list(df.columns)}")

    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df = df[df["text"].str.strip() != ""]
    print(f"[2] Setelah buang teks kosong: {len(df):,}")

    df["content"] = (df["title"] + ". " + df["text"]).map(clean_text)
    df = df.drop_duplicates(subset="content").reset_index(drop=True)
    print(f"[3] Setelah buang duplikat    : {len(df):,}")

    print("\nDistribusi kelas:")
    print(df["label"].value_counts().rename(index=LABEL_NAMES).to_string())
    if len(df) < 50_000:
        print("\n!! PERINGATAN: data < 50.000, di bawah syarat modul !!")

    # Cek arti label: baca beberapa judul tiap label
    print("\nContoh judul per label (pastikan sesuai LABEL_NAMES di config.py):")
    for lab in (0, 1):
        print(f"  label {lab} ({LABEL_NAMES[lab]}):")
        for t in df[df["label"] == lab]["title"].head(4):
            print("    -", t[:100])

    out = df[["content", "label"]]
    train, rest = train_test_split(out, test_size=0.2, stratify=out["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(DATA_DIR / f"{name}.csv", index=False)
    print(f"\nSplit -> train {len(train):,} | val {len(val):,} | test {len(test):,}")
    print(f"Tersimpan di {DATA_DIR}")


def load_splits():
    return tuple(pd.read_csv(DATA_DIR / f"{n}.csv") for n in ("train", "val", "test"))


if __name__ == "__main__":
    prepare()
