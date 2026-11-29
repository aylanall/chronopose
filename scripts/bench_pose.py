"""SCRUM-32. Воспроизводимое сравнение позы на одинаковых областях WILDTRACK."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def camera_boxes(root, camera, frame):
    annotations = root / "annotations_positions" / f"{frame:08d}.json"
    boxes = []
    for ann in json.loads(annotations.read_text()):
        v = next(v for v in ann["views"] if v["viewNum"] == camera - 1)
        if v["xmax"] > v["xmin"] >= 0 and v["ymax"] > v["ymin"] >= 0:
            boxes.append((ann["personID"], np.array([v[k] for k in ("xmin", "ymin", "xmax", "ymax")]) / 2))
    return boxes


def crops(root):
    for camera in (1, 2):
        for frame in range(0, 500, 5):
            image = cv2.imread(str(root / "Image_subsets" / f"C{camera}" / f"{frame:08d}.jpg"))
            boxes = sorted((pid, b.tolist()) for pid, b in camera_boxes(root, camera, frame)
                           if b[3] - b[1] >= 50 and b[0] > 2 and b[2] < 958 and b[1] > 2 and b[3] < 538)
            _, (x1, y1, x2, y2) = boxes[(frame // 5) % len(boxes)]
            dx, dy = (x2 - x1) * 0.22, (y2 - y1) * 0.13
            roi = image[max(0, int(y1-dy)):int(y2+dy+1), max(0, int(x1-dx)):int(x2+dx+1)]
            yield cv2.resize(roi, (160, 256))


def central(poses):
    # В обрезку может попасть сосед. Сопоставляем по центру уверенных суставов.
    valid = [p for p in poses if np.count_nonzero(p[:, 2] >= 0.3) >= 3]
    def distance(p):
        center = np.median(p[p[:, 2] >= 0.3, :2], axis=0)
        return np.linalg.norm((center - (80, 128)) / (160, 256))
    return min(valid, key=distance) if valid else np.zeros((17, 3))


def predictor(name, model):
    if name == "yolo":
        from ultralytics import YOLO

        yolo = YOLO(model, task="pose")
        def run(frame):
            result = yolo.predict(frame, imgsz=320, device="cpu", verbose=False)[0]
            return central(result.keypoints.data.cpu().numpy())
    elif name == "rtmpose":
        from rtmlib import RTMPose

        rtm = RTMPose(model, backend="onnxruntime")
        def run(frame):
            xy, scores = rtm(frame)
            return central(np.concatenate((xy, scores[:, :, None]), axis=2))
    else:
        import openpifpaf
        from PIL import Image

        net = openpifpaf.Predictor(checkpoint=model)
        def run(frame):
            predictions, _, _ = net.pil_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            return central([ann.data for ann in predictions])
    return run


def measure(run, images):
    latency, shifts, occlusion_drift = [], [], []
    lost = base = missed = common_count = 0
    for index, img in enumerate(images):
        if index == 0:
            run(img)
        start = perf_counter()
        original = run(img)
        latency.append(1000 * (perf_counter() - start))
        translated = cv2.warpAffine(img, np.float32([[1, 0, 4], [0, 1, 0]]), (160, 256),
                                    borderMode=cv2.BORDER_REPLICATE)
        shifted = run(translated)
        mask = (original[:, 2] >= 0.3) & (shifted[:, 2] >= 0.3)
        shifts.extend(np.linalg.norm(original[mask, :2] + [4, 0] - shifted[mask, :2], axis=1))
        covered = img.copy()
        covered[75:170, 35:105] = 114
        occluded = run(covered)
        visible = original[:, 2] >= 0.3
        retained = visible & (occluded[:, 2] >= 0.3)
        base += int(sum(visible))
        lost += int(sum(visible & ~retained))
        missed += int(not np.any(visible))
        common_count += int(sum(mask))
        occlusion_drift.extend(np.linalg.norm(original[retained, :2] - occluded[retained, :2], axis=1))
    return {"frames": len(latency), "missed_crops": missed, "ms_p50": float(np.median(latency)),
            "ms_p95": float(np.percentile(latency, 95)), "baseline_joints": base, "translation_pairs": common_count,
            "shift_error_px_p50": float(np.median(shifts)), "occlusion_lost": lost,
            "occlusion_loss_fraction": lost / base, "occlusion_drift_px_p50": float(np.median(occlusion_drift))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["yolo", "rtmpose", "openpifpaf"])
    parser.add_argument("model")
    parser.add_argument("--root", type=Path, default=Path("data/wildtrack"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = measure(predictor(args.backend, args.model), crops(args.root))
    args.output.write_text(json.dumps({args.backend: result}, indent=2) + "\n")
    print(result)
