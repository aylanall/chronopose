#!/usr/bin/env python3
"""Prepare sequence tensors for ChronoPose GRU training.

This script intentionally does not import PyTorch. It reuses the project's
SyntheticScene, SkeletonBuffer, feature-quality filter, and window_tensor so
that sequence preparation can be tested while PyTorch is still installing.

Output NPZ contains:
  x_train, y_train: (N, 30, 51), integer class labels
  x_val, y_val:     (M, 30, 51), integer class labels
  classes:          class names in label-index order
  train_seeds, val_seeds: scene IDs used in each split

The split is by whole scene/seed, never by overlapping windows from the same
scene, to reduce validation leakage.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the exact synthetic hard-negative transformation and timing constants
# used by the existing Random Forest training script.
from scripts.train_classifier import FPS, HOP, WIN, _tilt  # noqa: E402
from src.contracts import ACTIONS  # noqa: E402
from src.models.preprocess import SkeletonBuffer, features, window_tensor  # noqa: E402
from src.vision.synthetic import Actor, SyntheticScene  # noqa: E402

STEPS = 30
CHANNELS_PER_POINT = 3  # x, y, confidence
INPUT_SIZE = 17 * CHANNELS_PER_POINT


def generate_scene_sequences(seed: int) -> Tuple[List[np.ndarray], List[str]]:
    """Generate labelled 2-second skeleton sequences for one synthetic scene."""
    rnd = random.Random(seed)
    kind = rnd.choice(["walk", "stand", "fall", "fall", "bend", "squat"])
    speed = 0.0 if kind == "stand" else rnd.choice([-1, 1]) * rnd.uniform(15, 70)
    actor = Actor(
        1,
        rnd.uniform(120, 520),
        speed if kind != "squat" else 0.0,
        fall_at=rnd.uniform(3.0, 5.0) if kind == "fall" else None,
        fall_duration=rnd.uniform(0.5, 1.2),
        height_px=rnd.uniform(180, 380),
    )
    if kind in ("bend", "squat"):
        actor.speed = rnd.uniform(-10, 10)

    scene = SyntheticScene([actor])
    t_event = rnd.uniform(3.0, 5.0)
    jitter = rnd.uniform(0.5, 4.0)
    dropout = rnd.uniform(0.0, 0.15)

    buffer = SkeletonBuffer()
    sequences: List[np.ndarray] = []
    labels: List[str] = []
    next_t = WIN

    for obs in scene.frames(10.0, fps=FPS):
        t = obs.t
        person = obs.people[0]

        # Match the existing Random Forest data generator's difficult
        # non-fall examples: bending and squatting must not become falls.
        if kind in ("bend", "squat") and t_event <= t <= t_event + 2.5:
            u = np.sin(np.pi * (t - t_event) / 2.5)
            angle = float(rnd.uniform(55, 70))
            person = (
                _tilt(person, np.deg2rad(angle) * float(u), 0.0)
                if kind == "bend"
                else _tilt(person, 0.2 * float(u), 90.0 * float(u))
            )

        noisy_points = [
            (
                x + rnd.gauss(0.0, jitter),
                y + rnd.gauss(0.0, jitter),
                confidence if rnd.random() > dropout else 0.1,
            )
            for x, y, confidence in person.keypoints
        ]
        if rnd.random() > dropout:
            buffer.add(t, person.model_copy(update={"keypoints": noisy_points}))

        if t + 1e-9 < next_t:
            continue
        next_t += HOP

        window = buffer.window(t, WIN)
        quality = features(window, WIN)
        if quality is None or quality["coverage"] < 0.6:
            continue

        # Keep label timing consistent with scripts/train_classifier.py.
        if kind == "fall" and actor.fall_at is not None and t > actor.fall_at:
            since = t - actor.fall_at
            if since < 0.3:
                continue
            if since <= actor.fall_duration + 1.4:
                label = "fall"
            elif since < actor.fall_duration + 2.2:
                continue  # ambiguous recovery transition
            else:
                label = "lie"
        elif kind in ("stand", "squat") or abs(speed) < 12 or kind == "bend":
            label = "stand"
        else:
            label = "walk"

        # window_tensor: (3, 30, 17) -> GRU sequence: (30, 17*3).
        tensor = window_tensor(window, t_end=t, length=WIN, steps=STEPS)
        sequence = np.transpose(tensor, (1, 2, 0)).reshape(STEPS, INPUT_SIZE)
        if not np.isfinite(sequence).all():
            raise ValueError(f"Non-finite values in sequence for seed={seed}, t={t:.3f}")

        sequences.append(sequence.astype(np.float32, copy=False))
        labels.append(label)

    return sequences, labels


def _class_counts(y: np.ndarray) -> dict[str, int]:
    counts = Counter(int(value) for value in y.tolist())
    return {name: counts.get(index, 0) for index, name in enumerate(ACTIONS)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare synthetic skeleton sequences for SCRUM-41 GRU")
    parser.add_argument("--scenes", type=int, default=300, help="number of independent synthetic scenes")
    parser.add_argument("--out", type=Path, default=Path("%TEMP%") / "chronopose_gru_data.npz")
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    if args.scenes < 10:
        parser.error("--scenes must be at least 10 to make a meaningful scene-level split")

    # Resolve Windows %TEMP% when supplied literally; otherwise use the path as-is.
    out_text = str(args.out)
    if "%TEMP%" in out_text:
        import os
        out_text = out_text.replace("%TEMP%", os.environ.get("TEMP", str(Path.home() / "AppData/Local/Temp")))
    output = Path(out_text).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    scene_ids = list(range(args.seed, args.seed + args.scenes))
    random.Random(args.seed).shuffle(scene_ids)
    split_at = max(1, min(len(scene_ids) - 1, int(len(scene_ids) * 0.8)))
    train_seeds = scene_ids[:split_at]
    val_seeds = scene_ids[split_at:]

    x_train: List[np.ndarray] = []
    y_train: List[int] = []
    x_val: List[np.ndarray] = []
    y_val: List[int] = []
    label_to_id = {name: index for index, name in enumerate(ACTIONS)}

    for part, seeds in (("train", train_seeds), ("val", val_seeds)):
        xs = x_train if part == "train" else x_val
        ys = y_train if part == "train" else y_val
        for seed in seeds:
            sequences, labels = generate_scene_sequences(seed)
            xs.extend(sequences)
            ys.extend(label_to_id[label] for label in labels)

    if not x_train or not x_val:
        raise RuntimeError("No sequences generated. Increase --scenes or inspect the preprocessing filters.")

    Xtr = np.stack(x_train).astype(np.float32, copy=False)
    ytr = np.asarray(y_train, dtype=np.int64)
    Xva = np.stack(x_val).astype(np.float32, copy=False)
    yva = np.asarray(y_val, dtype=np.int64)

    # Every class should be represented in both splits before training.
    missing_train = [name for name, count in _class_counts(ytr).items() if count == 0]
    missing_val = [name for name, count in _class_counts(yva).items() if count == 0]
    summary = {
        "data": "synthetic",
        "purpose": "SCRUM-41 GRU pipeline smoke-test/training data; not real-world evaluation",
        "input_shape_per_sample": [STEPS, INPUT_SIZE],
        "source_window_tensor_shape": [3, STEPS, 17],
        "class_order": ACTIONS,
        "scenes_total": args.scenes,
        "scenes_train": len(train_seeds),
        "scenes_val": len(val_seeds),
        "train_sequences": int(len(ytr)),
        "val_sequences": int(len(yva)),
        "train_class_counts": _class_counts(ytr),
        "val_class_counts": _class_counts(yva),
        "missing_classes_train": missing_train,
        "missing_classes_val": missing_val,
        "seed": args.seed,
        "split": "by complete scene IDs; overlapping windows from one scene never cross splits",
    }

    np.savez_compressed(
        output,
        x_train=Xtr,
        y_train=ytr,
        x_val=Xva,
        y_val=yva,
        classes=np.asarray(ACTIONS),
        train_seeds=np.asarray(train_seeds, dtype=np.int64),
        val_seeds=np.asarray(val_seeds, dtype=np.int64),
    )
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"npz": str(output), "summary": str(summary_path), **summary}, ensure_ascii=False, indent=2))
    if missing_train or missing_val:
        print("WARNING: At least one class is absent in a split; increase --scenes before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
