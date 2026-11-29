"""Сохранение обоих номеров ByteTrack до и после пересечения в MOT17-02."""
import argparse
import json
import zipfile
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.vision.pose import YoloPoseTracker, iou


def controlled_crossing(model, device):
    """Контроль с известными траекториями из двух фотографических фрагментов."""
    from ultralytics.utils import ASSETS

    photo = cv2.imdecode(np.frombuffer((ASSETS / "bus.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    actors = [cv2.resize(photo[391:911, 45:226], (100, 280)), cv2.resize(photo[397:862, 217:347], (70, 245))]
    tracker = YoloPoseTracker(model, device=device, imgsz=640)
    pairs = []
    for n in range(81):
        img = np.full((480, 640, 3), 114, np.uint8)
        boxes = []
        for actor, (x, y) in zip(actors, [(55 + 5*n, 172), (480 - 5*n, 25)]):
            h, w = actor.shape[:2]
            img[y:y+h, x:x+w] = actor
            boxes.append((x, y, x+w, y+h))
        people = tracker(img, n/15)
        overlaps = np.array([[iou(box, p.bbox) for p in people] for box in boxes]).reshape(2, len(people))
        match = [None, None]
        for i, j in zip(*linear_sum_assignment(-overlaps)):
            if overlaps[i, j] >= 0.5:
                match[i] = people[j].track_id
        pairs.append(match)
    overlap = iou((265, 172, 365, 452), (270, 25, 340, 270))
    return {"frames": 81, "before": pairs[25], "after": pairs[60], "overlap_at_crossing": overlap,
            "both_ids_kept": None not in pairs[25] and pairs[25] == pairs[60],
            "frames_both_seen": sum(None not in pair for pair in pairs)}


def check(archive, model, device, count, roi=None, reference_boxes=False):
    if reference_boxes:
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))
    else:
        tracker = YoloPoseTracker(model, device=device, imgsz=960)
    history, events, last = {}, [], {}
    with zipfile.ZipFile(archive) as z:
        prefix = "MOT17-02-FRCNN/"
        gt = np.loadtxt(z.open(prefix + "gt/gt.txt"), delimiter=",")
        gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
        for n in range(1, count + 1):
            img = cv2.imdecode(np.frombuffer(z.read(prefix + f"img1/{n:06d}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            left, top, right, bottom = roi or (0, 0, w, h)
            img = img[top:bottom, left:right]
            boxes = {int(k): (x-1-left, y-1-top, x-1+w-left, y-1+h-top)
                     for _, k, x, y, w, h, *_ in gt[gt[:, 0] == n]
                     if left <= x-1+w/2 < right and top <= y-1+h/2 < bottom}
            keys = sorted(boxes)
            if reference_boxes:
                # Идентификаторы исключены из входа и порядок детекций меняется на каждом кадре.
                shuffled = np.random.default_rng(n).permutation(keys)
                det = np.array([(*boxes[k], 1.0, 0.0) for k in shuffled], dtype=np.float32).reshape(-1, 6)
                tracks = tracker.update(Boxes(det, img.shape[:2]), img)
                found = [(int(row[4]), row[:4]) for row in tracks]
            else:
                found = [(p.track_id, p.bbox) for p in tracker(img, n / 30)]
            sim = np.array([[iou(boxes[k], b) for _, b in found] for k in keys]).reshape(len(keys), len(found))
            match = {keys[i]: found[j][0] for i, j in zip(*linear_sum_assignment(-sim)) if sim[i, j] >= 0.5}
            history[n] = boxes, match
            old = history.pop(n - 15, None)
            if old is None:
                continue
            earlier, old_match = old
            for a, b in combinations(sorted(boxes.keys() & earlier.keys()), 2):
                def direction(frame, a=a, b=b):
                    return frame[a][0] + frame[a][2] - frame[b][0] - frame[b][2]
                if direction(earlier) * direction(boxes) >= 0 or n - last.get((a, b), -100) < 30:
                    continue
                if max(iou(frame[a], frame[b]) for frame in (earlier, boxes)) < 0.15:
                    continue
                last[a, b] = n
                observed = all(k in match and k in old_match for k in (a, b))
                kept = observed and all(match[k] == old_match[k] for k in (a, b))
                events.append({"frame": n, "gt": [a, b], "observable": observed, "both_ids_kept": kept})
    return {"frames": count, "reference_boxes": reference_boxes, "roi_xyxy": roi, "events": events,
            "crossings": len(events),
            "observable": sum(e["observable"] for e in events), "kept": sum(e["both_ids_kept"] for e in events)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", default="data/mot17-02.zip")
    p.add_argument("--model", default="models/yolo26n-pose.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", type=int, default=180)
    p.add_argument("--roi", type=int, nargs=4)
    p.add_argument("--reference-boxes", action="store_true")
    p.add_argument("--composite", action="store_true", help="Контроль двух пересекающихся траекторий")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    result = (controlled_crossing(args.model, args.device) if args.composite
              else check(args.archive, args.model, args.device, args.count, args.roi, args.reference_boxes))
    print(result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
