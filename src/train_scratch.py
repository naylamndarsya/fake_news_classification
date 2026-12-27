"""Training model dari nol: BiLSTM, BiGRU, atau Transformer.

Contoh:
    python -m src.train_scratch --model lstm
    python -m src.train_scratch --model gru
    python -m src.train_scratch --model transformer
"""
import argparse
import json
import time

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from .config import BILSTM_MAX_LEN, MODELS_DIR, SEED
from .data import load_splits
from .scratch_models import (
    DEFAULT_CFG,
    RESULT_NAMES,
    ScratchPredictor,
    build_model,
    build_vocab,
    encode,
)
from .utils import measure_latency, save_results, set_seed

DEFAULT_LR = {"lstm": 1e-3, "gru": 1e-3, "transformer": 5e-4}


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, n, preds, ys = 0.0, 0, [], []
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(yb)
            n += len(yb)
            preds.append(logits.argmax(1).cpu())
            ys.append(yb.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return total_loss / n, f1_score(ys, preds, average="macro"), ys, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "gru", "transformer"], required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=2)
    args = ap.parse_args()
    arch = args.model
    name = RESULT_NAMES[arch]
    lr = args.lr or DEFAULT_LR[arch]

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model: {name} | device: {device}")

    train, val, test = load_splits()
    vocab = build_vocab(train["content"].tolist())
    print("Ukuran vocab:", len(vocab))

    def make_loader(df, shuffle):
        x = encode(df["content"].tolist(), vocab, BILSTM_MAX_LEN)
        y = torch.tensor(df["label"].values, dtype=torch.long)
        return DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=shuffle)

    train_dl, val_dl, test_dl = make_loader(train, True), make_loader(val, False), make_loader(test, False)

    cfg = DEFAULT_CFG[arch]
    model = build_model(arch, len(vocab), BILSTM_MAX_LEN, **cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameter: {n_params/1e6:.2f} juta")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1, bad, best_state = -1.0, 0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        tr_loss, _, _, _ = run_epoch(model, train_dl, loss_fn, device, opt)
        va_loss, va_f1, _, _ = run_epoch(model, val_dl, loss_fn, device)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_f1"].append(va_f1)
        print(f"Epoch {ep}/{args.epochs} | train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} | val_f1 {va_f1:.4f}")
        if va_f1 > best_f1:
            best_f1, bad = va_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("Early stopping.")
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    _, _, y_true, y_pred = run_epoch(model, test_dl, loss_fn, device)

    out = MODELS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    (out / "vocab.json").write_text(json.dumps(vocab))
    (out / "meta.json").write_text(json.dumps({"arch": arch, "max_len": BILSTM_MAX_LEN, "cfg": cfg}))

    latency = measure_latency(ScratchPredictor(out, device="cpu"), test["content"].tolist())
    m = save_results(
        name, y_true, y_pred, history,
        extra={"train_time_sec": round(train_time, 1), "params_million": round(n_params / 1e6, 2),
               "latency_ms_cpu": round(latency, 1)},
    )
    print(f"\nTEST  acc {m['accuracy']:.4f} | prec {m['precision']:.4f} | rec {m['recall']:.4f} | f1 {m['f1']:.4f}")
    print(f"Latensi CPU: {latency:.1f} ms/artikel | model tersimpan di {out}")


if __name__ == "__main__":
    main()
