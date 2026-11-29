"""SCRUM-33/36/61. ByteTrack и три способа склейки при переключении ракурса."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.metrics import HOTA, Identity

from scripts.bench_pose import camera_boxes
from src.vision.identity import Appearance, IdentityManager, Topology
from src.vision.pose import YoloPoseTracker, iou


def observations(root, weights, reid, device):
    appearance = Appearance(reid)
    for n, frame in enumerate(range(0, 500, 5)):
        segment = n // 20
        camera = 1 + segment % 2
        if n % 20 == 0:
            tracker = YoloPoseTracker(weights, device=device)
        image = cv2.imread(str(root / "Image_subsets" / f"C{camera}" / f"{frame:08d}.jpg"))
        people = tracker(image, n / 2)
        vectors = appearance.vectors(image, people)
        gt = camera_boxes(root, camera, frame)
        yield {"camera": camera, "segment": segment, "time": n / 2, "gt": [i for i, _ in gt],
               "gt_boxes": [box.tolist() for _, box in gt], "local": [p.track_id for p in people],
               "boxes": [p.bbox for p in people], "vectors": [vectors[p.track_id].tolist()
               if p.track_id in vectors else None for p in people]}


def scores(data):
    for field in ("gt", "tracker"):
        frames = data[field + "_ids"]
        keys = sorted({v for ids in frames for v in ids})
        index = {v: i for i, v in enumerate(keys)}
        data["num_" + field + "_ids"] = len(index)
        data["num_" + field + "_dets"] = sum(map(len, frames))
        data[field + "_ids"] = [np.array([index[v] for v in ids], dtype=int) for ids in frames]
    ids = Identity({"PRINT_CONFIG": False}).eval_sequence(data)
    hota = HOTA().eval_sequence(data)
    return {"IDF1": float(ids["IDF1"]), "HOTA": float(np.mean(hota["HOTA"])),
            "DetA": float(np.mean(hota["DetA"])), "AssA": float(np.mean(hota["AssA"]))}


def evaluate(rows, mode):
    # Протокол переключает обзор раз в 10 с. Направления разрешены для ближайших 3 с.
    edges = [{"from": a, "to": b, "min_s": 0.25, "max_s": 3} for a, b in ((1, 2), (2, 1))]
    manager = IdentityManager(Topology(edges) if mode == "topology" else None)
    data = {"gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    previous = None
    last_matches = {}
    crossings = []
    transfers = []
    for row in rows:
        cam, t, seg, gt = (row[k] for k in ("camera", "time", "segment", "gt"))
        local = [(seg, x) for x in row["local"]]
        if previous is not None and previous != cam:
            manager.update(previous, t - 0.5, [], {})
        vectors = {key: np.array(vec) for key, vec in zip(local, row["vectors"]) if vec is not None}
        ids = manager.update(cam, t, local, vectors) if mode != "local" else {}
        # Неопределённый человек учитывается как отдельный локальный трек.
        pred = [("g", ids[key]) if ids.get(key) else ("l", *key) for key in local]
        sim = np.array([[iou(b, p) for p in row["boxes"]] for b in row["gt_boxes"]]).reshape(len(gt), len(pred))
        matched = {gt[i]: (pred[j], row["gt_boxes"][i]) for i, j in zip(*linear_sum_assignment(-sim))
                   if sim[i, j] >= 0.5}
        shared = last_matches.keys() & matched.keys()
        if previous == cam:
            for a, b in itertools.combinations(sorted(shared), 2):
                a0, b0 = last_matches[a][1], last_matches[b][1]
                a1, b1 = matched[a][1], matched[b][1]
                d0 = a0[0]+a0[2]-b0[0]-b0[2]
                d1 = a1[0]+a1[2]-b1[0]-b1[2]
                if d0*d1 < 0 and max(iou(a0, b0), iou(a1, b1)) >= 0.1:
                    crossings.append(all(last_matches[k][0] == matched[k][0] for k in (a, b)))
        elif previous is not None:
            transfers.extend(last_matches[k][0] == matched[k][0] for k in shared)
        last_matches, previous = matched, cam
        data["gt_ids"].append(gt)
        data["tracker_ids"].append(pred)
        data["similarity_scores"].append(sim)
    return {**scores(data), "crossing_pairs_kept": sum(crossings), "crossing_pairs": len(crossings),
            "switch_ids_kept": sum(transfers), "switch_ids_matched": len(transfers)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/wildtrack"))
    parser.add_argument("--model", default="models/yolo26n-pose.pt")
    parser.add_argument("--reid", default="data/osnet_x0_25_msmt17.onnx")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = list(observations(args.root, args.model, args.reid, args.device))
    results = {mode: evaluate(records, mode) for mode in ("local", "appearance", "topology")}
    print(results)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
