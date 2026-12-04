"""Compare original and temperature-scaled Random Forest on GMDC-SA24.

The same YOLO detections and source videos are fed to two independent
ChronoPose Pipeline instances: one with plain RF and one with calibrated RF.
Calibration is synthetic-domain only; this script measures its effect on the
GMDC-SA24 video-level fall-alert task, not calibration quality on real windows.

Run from D:\\chronopose-vision-env with CHRONOPOSE_REPO and
CHRONOPOSE_DATASET environment variables set.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import torch

torch.set_num_threads(2)
cv2.setNumThreads(1)

repo = Path(os.environ["CHRONOPOSE_REPO"])
dataset = Path(os.environ["CHRONOPOSE_DATASET"])
rf_path = Path.cwd() / "fall_forest.joblib"
calibration_path = repo / "models" / "fall_forest_calibration.json"
output = Path.cwd() / "gmdcsa24_rf_calibration_compare.csv"
summary_output = Path.cwd() / "gmdcsa24_rf_calibration_compare.json"

sys.path.insert(0, str(repo))

from src.contracts import Observation  # noqa: E402
from src.models.classifier import ForestClassifier  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.vision.pose import load_estimator  # noqa: E402


class LoggingForest:
    """Collect each probability vector while preserving ForestClassifier API."""

    def __init__(self, model_path: Path, calibration_file: Path | None = None) -> None:
        self.base = ForestClassifier(
            str(model_path),
            str(calibration_file) if calibration_file is not None else None,
        )
        self.records: list[dict[str, float]] = []

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        result = self.base.predict_proba(features)
        self.records.append(result.copy())
        return result


def metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    valid = [row for row in rows if not row.get("Error")]
    tp = sum(row["Label"] == "Fall" and int(row[f"{prefix}ConfirmedFall"]) == 1 for row in valid)
    fn = sum(row["Label"] == "Fall" and int(row[f"{prefix}ConfirmedFall"]) == 0 for row in valid)
    fp = sum(row["Label"] == "ADL" and int(row[f"{prefix}ConfirmedFall"]) == 1 for row in valid)
    tn = sum(row["Label"] == "ADL" and int(row[f"{prefix}ConfirmedFall"]) == 0 for row in valid)
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_alarm_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        "videos_evaluated": len(valid),
        "videos_with_errors": len(rows) - len(valid),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "recall": recall,
        "precision": precision,
        "F1": f1,
        "false_alarm_rate": false_alarm_rate,
    }


if not dataset.exists():
    raise FileNotFoundError(f"Dataset not found: {dataset}")
if not rf_path.is_file():
    raise FileNotFoundError(f"RF model not found: {rf_path}")
if not calibration_path.is_file():
    raise FileNotFoundError(f"Calibration config not found: {calibration_path}")

videos: list[tuple[str, str, Path]] = []
for subject in sorted(dataset.glob("Subject *"), key=lambda p: int(p.name.split()[-1])):
    for category in ("ADL", "Fall"):
        videos.extend((subject.name, category, path) for path in sorted((subject / category).glob("*.mp4")))
if len(videos) != 160:
    raise RuntimeError(f"Expected 160 videos, found {len(videos)}")

completed: set[str] = set()
if output.exists():
    with output.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Video") and not row.get("Error"):
                completed.add(row["Video"])

print("Total videos:", len(videos), flush=True)
print("Already processed:", len(completed), flush=True)
print("Remaining:", len(videos) - len(completed), flush=True)
print("Loading YOLO26n-pose on CPU...", flush=True)
estimator = load_estimator("yolo26n-pose.pt", device="cpu", imgsz=640)
plain = LoggingForest(rf_path)
calibrated = LoggingForest(rf_path, calibration_path)
print("Both RF variants loaded. Temperature:", calibrated.base.temperature, flush=True)

fields = [
    "Subject",
    "Label",
    "Video",
    "OriginalFrames",
    "ProcessedFrames",
    "DurationSec",
    "PlainWindows",
    "PlainWindowsOver060",
    "PlainMaxClassifierPFall",
    "PlainConfirmedAlerts",
    "PlainConfirmedFall",
    "CalibratedWindows",
    "CalibratedWindowsOver060",
    "CalibratedMaxClassifierPFall",
    "CalibratedConfirmedAlerts",
    "CalibratedConfirmedFall",
    "ProcessingSec",
    "ProcessingFPS",
    "Error",
]
mode = "a" if output.exists() else "w"
encoding = "utf-8-sig" if mode == "w" else "utf-8"

with output.open(mode, encoding=encoding, newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    if mode == "w":
        writer.writeheader()
        handle.flush()

    for index, (subject, category, video) in enumerate(videos, 1):
        video_key = str(video)
        if video_key in completed:
            continue
        print(f"\n[{index}/160] {subject} | {category} | {video.name}", flush=True)

        row: dict[str, Any] = {
            "Subject": subject,
            "Label": category,
            "Video": video_key,
            "OriginalFrames": 0,
            "ProcessedFrames": 0,
            "DurationSec": 0,
            "PlainWindows": 0,
            "PlainWindowsOver060": 0,
            "PlainMaxClassifierPFall": "",
            "PlainConfirmedAlerts": 0,
            "PlainConfirmedFall": 0,
            "CalibratedWindows": 0,
            "CalibratedWindowsOver060": 0,
            "CalibratedMaxClassifierPFall": "",
            "CalibratedConfirmedAlerts": 0,
            "CalibratedConfirmedFall": 0,
            "ProcessingSec": 0,
            "ProcessingFPS": 0,
            "Error": "",
        }

        try:
            estimator.reset()
            plain.records.clear()
            calibrated.records.clear()
            plain_pipeline = Pipeline(classifier=plain)
            calibrated_pipeline = Pipeline(classifier=calibrated)

            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise RuntimeError("Cannot open video")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise RuntimeError("Invalid video FPS")
            stride = max(1, round(fps / 15))
            frame_id = 0
            processed = 0
            plain_alerts = 0
            calibrated_alerts = 0
            start = time.perf_counter()

            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_id % stride == 0:
                        height, width = frame.shape[:2]
                        timestamp = frame_id / fps
                        people = estimator(frame, timestamp)
                        # Separate Observation instances prevent one Pipeline from
                        # mutating data seen by the other.
                        plain_observation = Observation(
                            camera_id=f"eval_plain_{index}",
                            frame_id=frame_id,
                            t=timestamp,
                            width=width,
                            height=height,
                            people=copy.deepcopy(people),
                        )
                        calibrated_observation = Observation(
                            camera_id=f"eval_cal_{index}",
                            frame_id=frame_id,
                            t=timestamp,
                            width=width,
                            height=height,
                            people=copy.deepcopy(people),
                        )
                        plain_alerts += len(plain_pipeline.on_observation(plain_observation))
                        calibrated_alerts += len(calibrated_pipeline.on_observation(calibrated_observation))
                        processed += 1
                    frame_id += 1
            finally:
                cap.release()

            elapsed = time.perf_counter() - start
            plain_probs = [float(p.get("fall", 0.0)) for p in plain.records]
            calibrated_probs = [float(p.get("fall", 0.0)) for p in calibrated.records]
            row.update(
                {
                    "OriginalFrames": frame_id,
                    "ProcessedFrames": processed,
                    "DurationSec": round(frame_id / fps, 2),
                    "PlainWindows": len(plain_probs),
                    "PlainWindowsOver060": sum(p >= 0.6 for p in plain_probs),
                    "PlainMaxClassifierPFall": round(max(plain_probs), 4) if plain_probs else "",
                    "PlainConfirmedAlerts": plain_alerts,
                    "PlainConfirmedFall": int(plain_alerts > 0),
                    "CalibratedWindows": len(calibrated_probs),
                    "CalibratedWindowsOver060": sum(p >= 0.6 for p in calibrated_probs),
                    "CalibratedMaxClassifierPFall": round(max(calibrated_probs), 4) if calibrated_probs else "",
                    "CalibratedConfirmedAlerts": calibrated_alerts,
                    "CalibratedConfirmedFall": int(calibrated_alerts > 0),
                    "ProcessingSec": round(elapsed, 2),
                    "ProcessingFPS": round(processed / max(elapsed, 0.001), 2),
                }
            )
            print(
                f"Frames={processed} | plain alerts={plain_alerts} | calibrated alerts={calibrated_alerts} | "
                f"plain max P(fall)={row['PlainMaxClassifierPFall']} | "
                f"calibrated max P(fall)={row['CalibratedMaxClassifierPFall']} | FPS={row['ProcessingFPS']}",
                flush=True,
            )
        except Exception as exc:
            row["Error"] = f"{type(exc).__name__}: {exc}"
            print("ERROR:", row["Error"], flush=True)

        writer.writerow(row)
        handle.flush()

with output.open("r", encoding="utf-8-sig", newline="") as handle:
    result_rows = list(csv.DictReader(handle))

summary = {
    "dataset": "GMDC-SA24",
    "total_videos": len(videos),
    "plain_rf": metrics(result_rows, "Plain"),
    "temperature_scaled_rf": metrics(result_rows, "Calibrated"),
    "temperature": calibrated.base.temperature,
    "calibration_source": "synthetic held-out scenes; real-domain calibration is not established by this evaluation",
    "csv": str(output),
}
summary_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("\n========== COMPARISON METRICS ==========")
print("Plain RF:", json.dumps(summary["plain_rf"], ensure_ascii=False))
print("Calibrated RF:", json.dumps(summary["temperature_scaled_rf"], ensure_ascii=False))
print("CSV:", output)
print("JSON:", summary_output)
