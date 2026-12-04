"""Классификаторы ChronoPose.

RuleClassifier — правила по признакам позы.
ForestClassifier — Random Forest на тех же признаках.
Опциональная калибровка вероятностей RF через Temperature Scaling
загружается только при явно переданном calibration_path.
"""
from __future__ import annotations

import json
import math
from typing import Dict, Optional, Protocol

from src.contracts import ACTIONS
from src.models.preprocess import feature_vector


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


class Classifier(Protocol):
    def predict_proba(self, f: Dict[str, float]) -> Dict[str, float]: ...


class RuleClassifier:
    """Падение = туловище быстро повернулось к горизонтали и плечи резко ушли вниз."""

    def __init__(
        self,
        fall_angle: float = 40.0,
        fall_drop: float = 0.8,
        fall_vdown: float = 1.0,
        lie_angle: float = 55.0,
        walk_speed: float = 0.2,
    ) -> None:
        self.fall_angle = fall_angle
        self.fall_drop = fall_drop
        self.fall_vdown = fall_vdown
        self.lie_angle = lie_angle
        self.walk_speed = walk_speed

    def predict_proba(self, f: Dict[str, float]) -> Dict[str, float]:
        fall = (
            _sig((f["angle_change"] - self.fall_angle) / 8)
            * _sig((f["drop"] - self.fall_drop) / 0.25)
            * _sig((f["vdown"] - self.fall_vdown) / 0.3)
        )
        lying = _sig((f["angle_end"] - self.lie_angle) / 8)
        upright = 1.0 - lying
        moving = _sig((f["speed_x"] - self.walk_speed) / 0.08)
        raw = {
            "fall": fall,
            "lie": lying * (1 - fall),
            "walk": upright * moving * (1 - fall),
            "stand": upright * (1 - moving) * (1 - fall),
        }
        total = sum(raw.values()) or 1.0
        return {key: raw[key] / total for key in ACTIONS}


class ForestClassifier:
    """Random Forest из joblib-файла.

    Если calibration_path не передан, поведение полностью совпадает с
    исходным некалиброванным классификатором. Для включения Temperature
    Scaling передайте JSON, созданный скриптом калибровки.
    """

    def __init__(
        self,
        path: str,
        calibration_path: Optional[str] = None,
    ) -> None:
        import joblib

        self.model = joblib.load(path)
        self.temperature: Optional[float] = None

        if calibration_path is not None:
            with open(calibration_path, encoding="utf-8") as file:
                calibration = json.load(file)

            method = calibration.get("method")
            expected_method = "multiclass_temperature_scaling_on_log_rf_probabilities"
            if method != expected_method:
                raise ValueError(
                    f"Unsupported calibration method {method!r}; "
                    f"expected {expected_method!r}"
                )

            temperature = float(calibration.get("temperature", 0.0))
            if not math.isfinite(temperature) or temperature <= 0.0:
                raise ValueError("Calibration temperature must be a finite positive number")

            calibration_classes = {
                str(label) for label in calibration.get("classes", [])
            }
            model_classes = {str(label) for label in self.model.classes_}
            if calibration_classes != model_classes:
                raise ValueError(
                    "Calibration classes do not match Random Forest classes: "
                    f"calibration={sorted(calibration_classes)}, "
                    f"model={sorted(model_classes)}"
                )

            self.temperature = temperature

    def predict_proba(self, f: Dict[str, float]) -> Dict[str, float]:
        raw = self.model.predict_proba([feature_vector(f)])[0]
        probabilities = [float(value) for value in raw]

        # Multiclass Temperature Scaling:
        # calibrated = softmax(log(probabilities) / temperature).
        # Small epsilon handles exact zero probabilities from Random Forest.
        if self.temperature is not None:
            logits = [
                math.log(max(probability, 1e-12)) / self.temperature
                for probability in probabilities
            ]
            max_logit = max(logits)
            exponentials = [math.exp(value - max_logit) for value in logits]
            denominator = sum(exponentials)
            probabilities = [value / denominator for value in exponentials]

        output = {key: 0.0 for key in ACTIONS}
        for label, probability in zip(self.model.classes_, probabilities):
            output[str(label)] = float(probability)
        return output


def load_classifier(
    kind: str = "rules",
    path: Optional[str] = None,
    calibration_path: Optional[str] = None,
) -> Classifier:
    if kind == "forest":
        return ForestClassifier(
            path or "models/fall_forest.joblib",
            calibration_path=calibration_path,
        )
    if calibration_path is not None:
        raise ValueError("Temperature Scaling is supported only for the forest classifier")
    return RuleClassifier()
