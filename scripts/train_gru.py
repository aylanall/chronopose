#!/usr/bin/env python3
"""Train the SCRUM-41 GRU baseline on a prepared NPZ dataset."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.experiment_manifest import build_manifest, git_state
from src.contracts import ACTIONS
from src.models.gru import SkeletonGRU, classification_metrics


def _device_from_arg(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return device


def _display_path(path: Path) -> str:
    """Return a repository-relative path or a basename, never a local absolute path."""
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def _evaluate(
    model: SkeletonGRU,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        loss = float(loss_fn(logits, y.to(device)).item())
        predictions = logits.argmax(dim=1).cpu().numpy()
    return loss, predictions


def main() -> int:
    temp_dir = Path(os.environ.get("TEMP", str(Path.home() / "AppData/Local/Temp")))
    parser = argparse.ArgumentParser(description="Train GRU on (30, 51) skeleton sequences")
    parser.add_argument("--data", type=Path, default=temp_dir / "chronopose_gru_data.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "fall_gru.pt")
    parser.add_argument("--metrics", type=Path, default=ROOT / "eval" / "gru_metrics.json")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--manifest", type=Path, help="write a new experiment manifest")
    args = parser.parse_args()
    if args.manifest and args.manifest.exists():
        parser.error("manifest already exists; choose a new experiment path")
    source_state = git_state()

    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience and batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_path = args.data.expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Prepared dataset not found: {data_path}")
    with np.load(data_path, allow_pickle=False) as data:
        x_train = np.asarray(data["x_train"], dtype=np.float32)
        y_train = np.asarray(data["y_train"], dtype=np.int64)
        x_val = np.asarray(data["x_val"], dtype=np.float32)
        y_val = np.asarray(data["y_val"], dtype=np.int64)
        classes = [str(value) for value in data["classes"].tolist()]

    if classes != ACTIONS:
        raise ValueError(f"Dataset class order {classes} does not match project ACTIONS {ACTIONS}")
    for name, x, y in (("train", x_train, y_train), ("validation", x_val, y_val)):
        if x.ndim != 3 or x.shape[1:] != (30, 51):
            raise ValueError(f"{name} inputs must have shape (N, 30, 51), got {x.shape}")
        if y.ndim != 1 or len(x) != len(y) or len(y) == 0:
            raise ValueError(f"Invalid {name} labels/input counts")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} data contains NaN or infinity")
        if np.any(y < 0) or np.any(y >= len(classes)):
            raise ValueError(f"{name} labels contain unknown class indices")

    train_counts = np.bincount(y_train, minlength=len(classes))
    val_counts = np.bincount(y_val, minlength=len(classes))
    if np.any(train_counts == 0) or np.any(val_counts == 0):
        raise ValueError(f"Every class must occur in train and validation. train={train_counts}, val={val_counts}")

    device = _device_from_arg(args.device)
    print(f"Device: {device}")
    print(f"Dataset: {data_path}")
    print(f"Train: {x_train.shape}; validation: {x_val.shape}; classes: {classes}")
    print("Data origin: synthetic (training/engineering check only; not real-world evaluation)")

    x_train_t = torch.from_numpy(x_train)
    y_train_t = torch.from_numpy(y_train)
    x_val_t = torch.from_numpy(x_val)
    y_val_t = torch.from_numpy(y_val)
    loader = DataLoader(
        TensorDataset(x_train_t, y_train_t),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    config = {
        "input_size": 51,
        "hidden_size": args.hidden_size,
        "num_layers": args.layers,
        "num_classes": len(classes),
        "dropout": args.dropout,
    }
    training_config = {
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
    }
    model = SkeletonGRU(**config).to(device)

    # Inverse-frequency class weights prevent the common stand class dominating the loss.
    weights = len(y_train) / (len(classes) * train_counts.astype(np.float64))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=(device.type == "cuda"))
            batch_y = batch_y.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_y)
            seen += len(batch_y)

        val_loss, val_pred = _evaluate(model, x_val_t, y_val_t, loss_fn, device)
        val_metrics = classification_metrics(y_val, val_pred, classes)
        train_loss = total_loss / max(seen, 1)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_accuracy={val_metrics['accuracy']:.4f}"
        )

        improved = (
            val_metrics["macro_f1"] > best_macro_f1 + 1e-6
            or (abs(val_metrics["macro_f1"] - best_macro_f1) <= 1e-6 and val_loss < best_val_loss)
        )
        if improved:
            best_macro_f1 = float(val_metrics["macro_f1"])
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": config,
                "classes": classes,
                "sequence_length": 30,
                "input_layout": "30 timesteps x 17 joints x (x, y, confidence)",
                "data_origin": "synthetic",
                "best_epoch": best_epoch,
                "seed": args.seed,
                "training_config": training_config,
            }
            torch.save(checkpoint, args.out)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping: no validation Macro-F1 improvement for {args.patience} epochs")
                break

    # Reload best checkpoint and produce final, reproducible validation report.
    saved = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    final_val_loss, final_pred = _evaluate(model, x_val_t, y_val_t, loss_fn, device)
    final_metrics = classification_metrics(y_val, final_pred, classes)
    report = {
        "task": "SCRUM-41",
        "model": "SkeletonGRU",
        "data_origin": "synthetic",
        "evaluation_scope": "synthetic validation only; not a real-world performance claim",
        "dataset": _display_path(data_path),
        "checkpoint": _display_path(args.out),
        "device": str(device),
        "training_config": training_config,
        "model_config": config,
        "best_epoch": int(saved["best_epoch"]),
        "validation_loss": float(final_val_loss),
        "train_sequences": int(len(y_train)),
        "validation_sequences": int(len(y_val)),
        "train_class_counts": {name: int(train_counts[i]) for i, name in enumerate(classes)},
        "validation_class_counts": {name: int(val_counts[i]) for i, name in enumerate(classes)},
        **final_metrics,
    }
    args.metrics.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.manifest:
        manifest = build_manifest(args.out, data_path, args.metrics, seed=args.seed, origin="synthetic",
                                  model_kind="SkeletonGRU", config={"training": training_config, "model": config},
                                  source=source_state)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)

    # Project process requires local MLflow tracking for model experiments.
    try:
        import mlflow
    except ImportError:
        print("MLflow не установлен: прогон не зарегистрирован. Установи requirements-dev.txt.")
    else:
        mlflow.set_experiment("chronopose-gru")
        with mlflow.start_run(run_name=f"SCRUM-41-GRU-seed-{args.seed}") as run:
            params = {
                "task": "SCRUM-41",
                "model": "SkeletonGRU",
                "device": str(device),
                "data_origin": "synthetic",
                "sequence_length": 30,
                "class_order": ",".join(classes),
                **{f"model_{key}": value for key, value in config.items()},
                **training_config,
            }
            mlflow.log_params({key: str(value) for key, value in params.items()})
            mlflow.set_tags(
                {
                    "evaluation_scope": "synthetic validation only; not real-world evaluation",
                    "task": "SCRUM-41",
                }
            )
            metrics_to_log = {
                "accuracy": float(final_metrics["accuracy"]),
                "macro_f1": float(final_metrics["macro_f1"]),
                "validation_loss": float(final_val_loss),
            }
            for class_name, class_metrics in final_metrics["per_class"].items():
                for metric_name in ("precision", "recall", "f1"):
                    metrics_to_log[f"{class_name}_{metric_name}"] = float(class_metrics[metric_name])
            mlflow.log_metrics(metrics_to_log)
            mlflow.log_artifact(str(args.metrics), artifact_path="reports")
            mlflow.log_artifact(str(args.out), artifact_path="models")
            if args.manifest:
                mlflow.log_artifact(str(args.manifest), artifact_path="reports")
            print(f"MLflow experiment: chronopose-gru; Run ID: {run.info.run_id}")

    print("\nFinal validation report:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
