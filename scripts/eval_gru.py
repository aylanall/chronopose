#!/usr/bin/env python3
"""Evaluate a trained SCRUM-41 GRU checkpoint on the NPZ validation split."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.models.gru import classification_metrics, load_gru_checkpoint


def _display_path(path: Path) -> str:
    """Return a repository-relative path or a basename, never a local absolute path."""
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def main() -> int:
    temp_dir = Path(os.environ.get("TEMP", str(Path.home() / "AppData/Local/Temp")))
    parser = argparse.ArgumentParser(description="Evaluate a saved GRU checkpoint")
    parser.add_argument("--data", type=Path, default=temp_dir / "chronopose_gru_data.npz")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "fall_gru.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "gru_eval.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset not found: {args.data}")
    if not args.model.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {args.model}")

    with np.load(args.data, allow_pickle=False) as data:
        x_val = np.asarray(data["x_val"], dtype=np.float32)
        y_val = np.asarray(data["y_val"], dtype=np.int64)
        classes = [str(value) for value in data["classes"].tolist()]

    model, checkpoint = load_gru_checkpoint(args.model, device)
    if classes != checkpoint["classes"]:
        raise ValueError(f"Dataset classes {classes} do not match checkpoint classes {checkpoint['classes']}")
    if x_val.ndim != 3 or x_val.shape[1:] != (30, model.input_size):
        raise ValueError(f"Expected validation shape (N, 30, {model.input_size}), got {x_val.shape}")
    if not np.isfinite(x_val).all():
        raise ValueError("Validation data contains NaN or infinity")

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_val).to(device))
        predictions = logits.argmax(dim=1).cpu().numpy()
    metrics = classification_metrics(y_val, predictions, classes)
    report = {
        "task": "SCRUM-41",
        "model": "SkeletonGRU",
        "data_origin": checkpoint.get("data_origin", "unknown"),
        "evaluation_scope": "validation split only; synthetic data is not real-world evaluation",
        "checkpoint": _display_path(args.model),
        "dataset": _display_path(args.data),
        "device": str(device),
        "validation_sequences": int(len(y_val)),
        **metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
