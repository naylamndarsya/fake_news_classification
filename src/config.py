import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "WELFake_Dataset.csv"
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42

# Dicek dari contoh judul yang dicetak `python -m src.data`: pada file CSV WELFake yang dipakai,
# label 0 berisi berita asli dan label 1 berisi hoaks (kebalikan dari deskripsi di Zenodo).
LABEL_NAMES = {0: "Real", 1: "Fake"}

BILSTM_MAX_LEN = 300
BERT_MAX_LEN = 256

# Bisa berupa folder lokal ATAU repo id Hugging Face (mis. "username/fake-news-distilbert")
# Atur lewat environment variable saat deploy.
DISTILBERT_SOURCE = os.getenv("DISTILBERT_SOURCE", str(MODELS_DIR / "distilbert"))