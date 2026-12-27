"""Training model 2: DistilBERT (fine-tuning, Hugging Face).

Jalankan di GPU (mis. Google Colab T4):  python -m src.train_distilbert
Coba cepat di CPU:                        python -m src.train_distilbert --sample 2000 --epochs 1
"""
import argparse
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from .config import BERT_MAX_LEN, MODELS_DIR, SEED
from .data import load_splits
from .distilbert_model import DistilBertPredictor
from .utils import compute_metrics_dict, measure_latency, save_results, set_seed

MODEL_NAME = "distilbert-base-uncased"


class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df["content"].tolist()
        self.labels = df["label"].tolist()
        self.tok = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, max_length=BERT_MAX_LEN)
        enc["labels"] = self.labels[i]
        return enc


def hf_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    m = compute_metrics_dict(labels, preds)
    return {"accuracy": m["accuracy"], "f1": m["f1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--sample", type=int, default=0, help="pakai N data train saja (untuk uji cepat)")
    args = ap.parse_args()

    set_seed(SEED)
    train, val, test = load_splits()
    if args.sample:
        train = train.sample(args.sample, random_state=SEED)
        val = val.sample(min(len(val), max(args.sample // 4, 200)), random_state=SEED)
        test = test.sample(min(len(test), max(args.sample // 4, 200)), random_state=SEED)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    train_ds, val_ds, test_ds = (NewsDataset(d, tok) for d in (train, val, test))

    targs = TrainingArguments(
        output_dir=str(MODELS_DIR / "distilbert_ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        seed=SEED,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=hf_metrics,
    )

    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    log = trainer.state.log_history
    history = {
        "val_loss": [e["eval_loss"] for e in log if "eval_loss" in e],
        "val_f1": [e["eval_f1"] for e in log if "eval_f1" in e],
    }

    out = trainer.predict(test_ds)
    y_pred = np.argmax(out.predictions, axis=-1)

    save_dir = MODELS_DIR / "distilbert"
    trainer.save_model(str(save_dir))
    tok.save_pretrained(str(save_dir))

    n_params = sum(p.numel() for p in model.parameters())
    latency = measure_latency(DistilBertPredictor(save_dir, BERT_MAX_LEN, device="cpu"), test["content"].tolist())
    m = save_results(
        "distilbert", out.label_ids, y_pred, history,
        extra={"train_time_sec": round(train_time, 1), "params_million": round(n_params / 1e6, 2),
               "latency_ms_cpu": round(latency, 1)},
    )
    print(f"\nTEST  acc {m['accuracy']:.4f} | prec {m['precision']:.4f} | rec {m['recall']:.4f} | f1 {m['f1']:.4f}")
    print(f"Latensi CPU: {latency:.1f} ms/artikel | model tersimpan di {save_dir}")


if __name__ == "__main__":
    main()
