"""Train the CNN, keep the best epoch (validation macro-F1), evaluate it on the test split.

Locally:
    python -m thermal.train --data-dir data/synthetic --out runs/local

On AWS SageMaker the same script runs inside the PyTorch training container: the data channel
and the model folder come from SageMaker environment variables (see sagemaker/launch.py).
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from thermal.data import ThermalDataset, read_labels, split
from thermal.evaluate import evaluate_split, save_reports
from thermal.model import ThermalCNN, count_parameters
from thermal.synth import CLASSES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("SM_CHANNEL_TRAINING", "data/synthetic"))
    p.add_argument("--out", default=os.environ.get("SM_MODEL_DIR", "runs/local"))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6, help="early stopping on validation macro-F1")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    losses, preds, targets = [], [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.item() * len(y))
            preds += logits.argmax(1).tolist()
            targets += y.tolist()
    return sum(losses) / len(targets), f1_score(targets, preds, average="macro")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows, test_rows = split(read_labels(data_dir), args.seed)
    train_ds = ThermalDataset(data_dir, train_rows, args.size, train=True, seed=args.seed)
    val_ds = ThermalDataset(data_dir, val_rows, args.size)
    test_ds = ThermalDataset(data_dir, test_rows, args.size)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)
    print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)} | device {device}")

    # Class weights: inverse frequency, so a rare anomaly class is not ignored on real data
    counts = np.bincount(train_ds.y, minlength=len(CLASSES))
    weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)

    model = ThermalCNN(n_classes=len(CLASSES)).to(device)
    print(f"ThermalCNN: {count_parameters(model):,} trainable parameters")
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best_f1, best_epoch, waited = [], -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_f1 = run_epoch(model, train_dl, loss_fn, device, optimizer)
        val_loss, val_f1 = run_epoch(model, val_dl, loss_fn, device)
        scheduler.step()
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "train_f1": train_f1, "val_f1": val_f1}
        )
        print(
            f"epoch {epoch:02d}  train loss {train_loss:.3f} f1 {train_f1:.3f}  "
            f"val loss {val_loss:.3f} f1 {val_f1:.3f}  ({time.perf_counter() - start:.0f}s)"
        )
        if val_f1 > best_f1:
            best_f1, best_epoch, waited = val_f1, epoch, 0
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "size": args.size}, out / "model.pt")
        else:
            waited += 1
            if waited >= args.patience:
                print(f"early stopping: no improvement for {args.patience} epochs")
                break

    checkpoint = torch.load(out / "model.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = evaluate_split(model, test_ds, device)
    metrics.update({"best_epoch": best_epoch, "best_val_f1": best_f1, "parameters": count_parameters(model)})
    save_reports(out, metrics, history)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}, indent=2))


if __name__ == "__main__":
    main()
