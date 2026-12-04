"""Fit and evaluate multiclass temperature scaling for ChronoPose Random Forest.

Uses the deterministic synthetic scenes already defined in scripts/train_classifier.py.
The original RF training split is assumed to be 225 scenes with seeds 0..224,
while its held-out synthetic validation pool uses seeds 10000..10074.
We split that validation pool by scene: first part for fitting T, second for
independent evaluation. No model weights are changed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_classifier import dataset  # noqa: E402


def softmax(logits: np.ndarray, axis: int = 1) -> np.ndarray:
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    # Temperature scaling for a probability-based model: use log(p) as logits.
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    return softmax(logits / temperature)


def multiclass_nll(y_true: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> float:
    class_to_index = {name: i for i, name in enumerate(classes)}
    indices = np.asarray([class_to_index[str(y)] for y in y_true], dtype=int)
    chosen = probabilities[np.arange(len(indices)), indices]
    return float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))


def multiclass_brier(y_true: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> float:
    class_to_index = {name: i for i, name in enumerate(classes)}
    indices = np.asarray([class_to_index[str(y)] for y in y_true], dtype=int)
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(indices)), indices] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def top_label_ece(y_true: np.ndarray, probabilities: np.ndarray, classes: list[str], bins: int = 15) -> float:
    class_to_index = {name: i for i, name in enumerate(classes)}
    true_indices = np.asarray([class_to_index[str(y)] for y in y_true], dtype=int)
    predicted_indices = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    correct = (predicted_indices == true_indices).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        if i == bins - 1:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            mask = (confidence >= edges[i]) & (confidence < edges[i + 1])
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def binary_fall_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str],
    bins: int = 15,
) -> dict[str, float]:
    fall_index = classes.index("fall")
    p_fall = probabilities[:, fall_index]
    actual_fall = (y_true == "fall").astype(float)
    brier = float(np.mean((p_fall - actual_fall) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        if i == bins - 1:
            mask = (p_fall >= edges[i]) & (p_fall <= edges[i + 1])
        else:
            mask = (p_fall >= edges[i]) & (p_fall < edges[i + 1])
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(actual_fall[mask].mean()) - float(p_fall[mask].mean()))
    return {"brier": brier, "ece": float(ece)}


def evaluate(y_true: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> dict[str, Any]:
    predictions = np.asarray(classes)[np.argmax(probabilities, axis=1)]
    accuracy = float(np.mean(predictions == y_true))
    return {
        "windows": int(len(y_true)),
        "accuracy": accuracy,
        "multiclass_nll": multiclass_nll(y_true, probabilities, classes),
        "multiclass_brier": multiclass_brier(y_true, probabilities, classes),
        "top_label_ece_15_bins": top_label_ece(y_true, probabilities, classes),
        "fall_probability": binary_fall_metrics(y_true, probabilities, classes),
        "class_counts": {name: int(np.sum(y_true == name)) for name in classes},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit RF temperature scaling on held-out synthetic scenes")
    parser.add_argument("--model", default=str(ROOT / "models" / "fall_forest.joblib"))
    parser.add_argument("--cal-scenes", type=int, default=40, help="number of calibration scenes")
    parser.add_argument("--test-scenes", type=int, default=35, help="number of independent test scenes")
    parser.add_argument("--seed", type=int, default=10_000, help="start seed of the held-out scene pool")
    parser.add_argument("--metrics", default=str(ROOT / "eval" / "temperature_scaling_metrics.json"))
    parser.add_argument("--config", default=str(ROOT / "models" / "fall_forest_calibration.json"))
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"RF model not found: {model_path}")
    if args.cal_scenes < 1 or args.test_scenes < 1:
        raise ValueError("cal-scenes and test-scenes must both be >= 1")

    model = joblib.load(model_path)
    classes = [str(c) for c in model.classes_]
    if "fall" not in classes:
        raise RuntimeError(f"RF model has no 'fall' class. Model classes: {classes}")

    print("Generating held-out synthetic calibration scenes...", flush=True)
    x_cal, y_cal, _ = dataset(args.cal_scenes, args.seed)
    x_test, y_test, _ = dataset(args.test_scenes, args.seed + args.cal_scenes)
    if len(y_cal) == 0 or len(y_test) == 0:
        raise RuntimeError("No valid feature windows generated; cannot calibrate")

    p_cal = np.asarray(model.predict_proba(x_cal), dtype=float)
    p_test = np.asarray(model.predict_proba(x_test), dtype=float)

    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        scaled = apply_temperature(p_cal, temperature)
        return multiclass_nll(y_cal, scaled, classes)

    # Optimize log(T), so T is always positive. Bounds correspond to T in [0.05, 20].
    result = minimize_scalar(objective, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    temperature = float(np.exp(result.x))

    p_cal_scaled = apply_temperature(p_cal, temperature)
    p_test_scaled = apply_temperature(p_test, temperature)

    report = {
        "method": "multiclass_temperature_scaling_on_log_rf_probabilities",
        "model_path": str(model_path),
        "model_classes": classes,
        "temperature": temperature,
        "calibration_split": {
            "source": "deterministic synthetic scenes from scripts/train_classifier.py",
            "scene_seed_start": args.seed,
            "scenes": args.cal_scenes,
            "windows": int(len(y_cal)),
        },
        "independent_test_split": {
            "source": "deterministic synthetic scenes from scripts/train_classifier.py",
            "scene_seed_start": args.seed + args.cal_scenes,
            "scenes": args.test_scenes,
            "windows": int(len(y_test)),
        },
        "calibration_metrics_before": evaluate(y_cal, p_cal, classes),
        "calibration_metrics_after": evaluate(y_cal, p_cal_scaled, classes),
        "test_metrics_before": evaluate(y_test, p_test, classes),
        "test_metrics_after": evaluate(y_test, p_test_scaled, classes),
        "warning": (
            "Synthetic-domain calibration only. Do not claim this establishes real-world calibration; "
            "the calibration must be validated on independently labelled real windows when available."
        ),
    }

    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    config_path = Path(args.config)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "method": report["method"],
        "temperature": temperature,
        "classes": classes,
        "fit_data": "synthetic_holdout_scenes",
        "fit_scene_seed_start": args.seed,
        "fit_scenes": args.cal_scenes,
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n========== TEMPERATURE SCALING ==========")
    print(f"Temperature: {temperature:.6f}")
    print("Calibration windows:", len(y_cal), "| Test windows:", len(y_test))
    print("TEST before:", json.dumps(report["test_metrics_before"], ensure_ascii=False))
    print("TEST after: ", json.dumps(report["test_metrics_after"], ensure_ascii=False))
    print("Metrics:", metrics_path)
    print("Calibration config:", config_path)
    print("NOTE:", report["warning"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
