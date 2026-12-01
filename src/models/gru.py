"""GRU baseline for 2-second COCO-17 skeleton sequences (SCRUM-41).

Input for one sample: (30, 51) = 30 timesteps x (17 joints * x/y/confidence).
The model returns four logits in the order stored in the checkpoint/classes list.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
from torch import nn


class SkeletonGRU(nn.Module):
    """A small GRU classifier for fixed-length skeleton sequences."""

    def __init__(
        self,
        input_size: int = 51,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0 or num_layers <= 0 or num_classes <= 1:
            raise ValueError("Model dimensions must be positive; num_classes must be > 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.num_classes = int(num_classes)
        self.dropout_rate = float(dropout)

        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_size, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for x shaped (batch, time, features)."""
        if x.ndim != 3:
            raise ValueError(f"Expected input with 3 dimensions (B,T,F), got shape {tuple(x.shape)}")
        if x.shape[-1] != self.input_size:
            raise ValueError(f"Expected {self.input_size} features per timestep, got {x.shape[-1]}")
        if x.shape[1] <= 0:
            raise ValueError("Sequence must contain at least one timestep")
        _, hidden = self.gru(x)
        # For a unidirectional GRU, the last layer's final hidden state is hidden[-1].
        return self.classifier(hidden[-1])


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]
) -> Dict[str, Any]:
    """Compute accuracy, macro-F1, per-class metrics and confusion matrix (pure NumPy)."""
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    names = [str(name) for name in class_names]
    if true.shape != pred.shape or true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with the same shape")
    n_classes = len(names)
    if n_classes < 2:
        raise ValueError("At least two class names are required")
    if np.any(true < 0) or np.any(true >= n_classes) or np.any(pred < 0) or np.any(pred >= n_classes):
        raise ValueError("Class index is outside class_names")

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (true, pred), 1)
    per_class: Dict[str, Dict[str, float]] = {}
    f1_values = []
    for index, name in enumerate(names):
        tp = int(cm[index, index])
        fp = int(cm[:, index].sum() - tp)
        fn = int(cm[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(cm[index, :].sum()),
        }

    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "macro_f1": float(np.mean(f1_values)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_order": names,
    }


def load_gru_checkpoint(
    checkpoint_path: str | Path, device: str | torch.device = "cpu"
) -> Tuple[SkeletonGRU, Dict[str, Any]]:
    """Load a checkpoint produced by scripts/train_gru.py."""
    target_device = torch.device(device)
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location=target_device, weights_only=False)
    except TypeError:  # compatibility with older PyTorch versions
        checkpoint = torch.load(str(checkpoint_path), map_location=target_device)

    required = {"model_state_dict", "config", "classes"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")
    config = checkpoint["config"]
    model = SkeletonGRU(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, checkpoint


def predict_sequence(
    model: SkeletonGRU,
    sequence: np.ndarray,
    class_names: Sequence[str],
    device: str | torch.device = "cpu",
) -> Dict[str, float]:
    """Run one (30, 51) sequence and return class probabilities."""
    values = np.asarray(sequence, dtype=np.float32)
    if values.shape != (30, model.input_size):
        raise ValueError(f"Expected one sequence with shape (30, {model.input_size}), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Sequence contains NaN or infinite values")
    names = [str(name) for name in class_names]
    if len(names) != model.num_classes:
        raise ValueError("class_names length does not match model output size")
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(values).unsqueeze(0).to(target_device)
        probabilities = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    return {name: float(probabilities[i]) for i, name in enumerate(names)}
