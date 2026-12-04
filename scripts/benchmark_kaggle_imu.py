"""Replay the published 20 Hz Kaggle IMU recordings through the existing receiver.

No tuning: the shipping impact threshold, two-second causal windows, 0.5 s hop.
This tests impact corroboration, NOT standalone fall detection or multimodal fusion.
"""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from src.bus import InMemoryBus
from src.contracts import ImuSample
from src.iot.receiver import IMPACT_MS2, ImuReceiver

FALL = {"fall", "rfall", "lfall", "light"}
ADL = {"sit", "walk", "step"}


def evaluate(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(rows) % 400:
        raise ValueError("expected complete 400-sample trials")
    results = []
    start = time.perf_counter()
    for trial in range(0, len(rows), 400):
        block = rows[trial:trial + 400]
        labels = {row["label"] for row in block}
        if labels <= FALL:
            target = True
        elif labels <= ADL:
            target = False
        else:
            raise ValueError(f"unknown or inconsistent binary labels: {labels}")
        bus = InMemoryBus()
        receiver = ImuReceiver(bus)
        impacts = []
        for i, row in enumerate(block):
            acc = tuple(float(row[k]) for k in ("xAcc", "yAcc", "zAcc"))
            gyro = tuple(float(row[k]) for k in ("xGyro", "yGyro", "zGyro"))
            if not all(math.isfinite(x) for x in (*acc, *gyro)):
                raise ValueError("nonfinite sensor sample")
            t = i / 20
            sample = ImuSample(device_id="imu", sequence=i, t_phone=t, t_server=t, acc=acc, gyro=gyro)
            bus.publish("cps/imu/imu/telemetry", sample.model_dump())
            if i >= 39 and (i + 1) % 10 == 0:
                impacts.append(receiver.impact("imu", t - 2, t))
        if receiver.rejected or receiver.count["imu"] != 400 or any(x is None for x in impacts):
            raise RuntimeError("sensor replay lost or rejected samples")
        results.append({"trial": trial // 400, "label": "+".join(sorted(labels)),
                        "fall": target, "impact": any(impacts), "windows": len(impacts)})
    counts = defaultdict(int)
    by_label = defaultdict(lambda: {"n": 0, "impact": 0})
    for row in results:
        counts["tp" if row["fall"] and row["impact"] else "fn" if row["fall"] else
               "fp" if row["impact"] else "tn"] += 1
        by_label[row["label"]]["n"] += 1
        by_label[row["label"]]["impact"] += int(row["impact"])
    tp, fn, fp, tn = (counts[k] for k in ("tp", "fn", "fp", "tn"))
    return {"scope": "IMU impact corroboration on staged trial recordings, not fall-event detection",
            "source": "enricogrimaldi/falls-vs-normal-activities", "version": 1,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "trials": len(results),
            "samples": len(rows), "sample_rate_hz": 20, "threshold_ms2": IMPACT_MS2,
            "window_s": 2, "hop_s": .5, "confusion": dict(counts), "by_label": dict(by_label),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "wall_s": time.perf_counter() - start, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
