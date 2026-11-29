"""Проверка передачи номера на размеченных рамках двух камер независимо от качества детектора."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.bench_pose import camera_boxes
from src.vision.identity import Appearance, IdentityManager, Topology
from src.vision.pose import YoloPoseTracker, iou


def calibrate(root):
    transforms = {}
    for cam in (1, 2):
        pixels, metres = [], []
        for f in range(0, 50, 5):
            anns = json.loads((root / "annotations_positions" / f"{f:08d}.json").read_bytes())
            positions = {a["personID"]: a["positionID"] for a in anns}
            for pid, (x1, y1, x2, y2) in camera_boxes(root, cam, f):
                if 1 < x1 < x2 < 958 and 1 < y1 < y2 < 538:
                    pos = positions[pid]
                    pixels.append([(x1+x2)/2, y2])
                    metres.append([pos % 480 * 0.025, pos // 480 * 0.025])
        transforms[cam], _ = cv2.findHomography(np.float64(pixels), np.float64(metres), cv2.RANSAC, 0.15)
    return transforms


def project(matrix, point):
    return cv2.perspectiveTransform(np.asarray(point, dtype=float).reshape(1, 1, 2), matrix)[0, 0]


def single_person_trials(root, weights, model, transforms=None):
    """Два фиксированных виртуальных окна камеры, выбранных по первой разметке."""
    encoder = Appearance(weights)
    base = 50 if transforms else 0
    refs = [dict(camera_boxes(root, c, base)) for c in (1, 2)]
    ids = sorted(pid for pid in refs[0].keys() & refs[1].keys()
                 if all(b[3]-b[1] >= 45 and b[2]-b[0] >= 18 for b in (refs[0][pid], refs[1][pid])))
    outcomes = []
    for pid in ids[:12]:
        manager = IdentityManager(Topology([{"from": 1, "to": 2, "min_s": 0.25, "max_s": 5}]))
        predicted = []
        for cam in (1, 2):
            tracker = YoloPoseTracker(model, imgsz=320, device="cpu")
            ids_seen = []
            x1, y1, x2, y2 = refs[cam-1][pid]
            w, h = x2-x1, y2-y1
            left, top = max(0, int(x1-0.4*w)), max(0, int(y1-0.2*h))
            right, bottom = min(960, int(x2+0.4*w)), min(540, int(y2+0.2*h))
            for n in range(3):
                f = base + 5 * (n + (cam-1)*3)
                img = cv2.imread(str(root / "Image_subsets" / f"C{cam}" / f"{f:08d}.jpg"))
                roi = cv2.resize(img[top:bottom, left:right], (192, 320))
                people = tracker(roi, f/10)
                floor = {}
                if transforms:
                    for p in people:
                        feet = [(x, y) for x, y, c in p.keypoints[15:] if c >= 0.5]
                        if feet:
                            u, v = max(feet, key=lambda pt: pt[1])
                            floor[p.track_id] = project(transforms[cam], [left+u*(right-left)/192,
                                                                          top+v*(bottom-top)/320])
                gids = manager.update(cam, f/10, [p.track_id for p in people], encoder.vectors(roi, people), floor)
                expected = dict(camera_boxes(root, cam, f)).get(pid)
                if expected is None:
                    continue
                expected = (expected - [left, top, left, top]) * np.tile([192/(right-left), 320/(bottom-top)], 2)
                matches = [(iou(expected, p.bbox), p.track_id) for p in people]
                if matches and max(matches)[0] >= 0.5:
                    ids_seen.append(gids[max(matches)[1]])
            manager.update(cam, f/10, [], {})
            predicted.append(next((g for g in reversed(ids_seen) if g is not None), None))
        outcomes.append({"person": pid, "observed_both": None not in predicted,
                         "kept": None not in predicted and predicted[0] == predicted[1]})
    return outcomes


def measure(root, weights, transforms=None, start=0):
    encoder = Appearance(weights)
    topology = Topology([{"from": 1, "to": 2, "min_s": 0.25, "max_s": 4}])
    correct = wrong = unknown = total = 0
    rng = np.random.default_rng(20261128)
    for base in range(start, 500, 50):
        manager = IdentityManager(topology)
        previous = {}
        for camera in (1, 2):
            local = {}
            for step in range(3):
                frame = base + 5 * (step + 3 * (camera - 1))
                image = cv2.imread(str(root / "Image_subsets" / f"C{camera}" / f"{frame:08d}.jpg"))
                boxes = camera_boxes(root, camera, frame)
                for pid, _ in boxes:
                    if pid not in local:
                        local[pid] = int(rng.integers(1, 2**48))
                features = encoder.encode_boxes(image, [(local[pid], box) for pid, box in boxes])
                when = (frame - base) / 10
                floor = {local[pid]: project(transforms[camera], [(b[0]+b[2])/2, b[3]])
                         for pid, b in boxes} if transforms else None
                current = manager.update(camera, when, [local[pid] for pid, _ in boxes], features, floor)
                if step == 2:
                    snapshot = {pid: current[local[pid]] for pid, _ in boxes}
            if camera == 1:
                previous = snapshot
                manager.update(1, when, [], {})
                continue
            for pid in previous.keys() & snapshot.keys():
                if previous[pid] is None:
                    continue
                total += 1
                if snapshot[pid] is None:
                    unknown += 1
                elif snapshot[pid] == previous[pid]:
                    correct += 1
                elif snapshot[pid] in previous.values():
                    wrong += 1
    return {"eligible": total, "correct": correct, "wrong_previous_id": wrong, "unknown": unknown,
            "new_id": total - correct - wrong - unknown, "trials": len(range(start, 500, 50))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/wildtrack"))
    p.add_argument("--weights", default="data/osnet_x0_25_msmt17.onnx")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="models/yolo26n-pose.pt")
    p.add_argument("--shared-floor", action="store_true", help="Калибровать на первых 10 временных отметках")
    args = p.parse_args()
    transforms = calibrate(args.root) if args.shared_floor else None
    start = 50 if transforms else 0
    result = measure(args.root, args.weights, transforms, start)
    if transforms:
        result["appearance_same_holdout"] = measure(args.root, args.weights, start=start)
    result["single_person_windows"] = single_person_trials(args.root, args.weights, args.model, transforms)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
