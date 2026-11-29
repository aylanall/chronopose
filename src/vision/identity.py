"""Псевдонимы в пределах сеанса. Внешность и история переходов живут в памяти."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment


class Topology:
    def __init__(self, edges):
        self.edges = {}
        for edge in edges:
            key = (edge["from"], edge["to"])
            lo, hi = float(edge["min_s"]), float(edge["max_s"])
            if key in self.edges or key[0] == key[1] or not 0 <= lo <= hi or not math.isfinite(hi):
                raise ValueError(f"Некорректный переход {key}")
            self.edges[key] = lo, hi

    @classmethod
    def load(cls, path):
        return cls(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["transitions"])

    def allows(self, origin, target, elapsed):
        interval = self.edges.get((origin, target))
        return interval is not None and interval[0] <= elapsed <= interval[1]


class Appearance:
    """OSNet x0.25 MSMT17, RGB/ImageNet; один сеанс ONNX на камеру."""

    def __init__(self, weights):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.net = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        inp = self.net.get_inputs()[0]
        self.name = inp.name
        self.batch = inp.shape[0] if isinstance(inp.shape[0], int) else 1
        self.mean = np.float32([0.485, 0.456, 0.406])
        self.std = np.float32([0.229, 0.224, 0.225])

    def vectors(self, frame, people):
        qualified = [(p.track_id, p.bbox) for p in people
                     if p.score >= 0.5 and sum(c >= 0.4 for _, _, c in p.keypoints[5:]) >= 4]
        return self.encode_boxes(frame, qualified)

    def encode_boxes(self, frame, boxes):
        h, w = frame.shape[:2]
        ids, crops = [], []
        for tid, box in boxes:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            if x2 - x1 < 12 or y2 - y1 < 32:
                continue
            crop = cv2.resize(frame[y1:y2, x1:x2], (128, 256))[:, :, ::-1]
            rgb = (crop.astype(np.float32) / 255 - self.mean) / self.std
            rgb[:48] = 0  # верхняя часть рамки исключена из признаков внешности
            crops.append(rgb.transpose(2, 0, 1))
            ids.append(tid)
        output = {}
        for start in range(0, len(ids), self.batch):
            part = crops[start:start + self.batch]
            blob = np.zeros((self.batch, 3, 256, 128), np.float32)
            blob[:len(part)] = part
            features = self.net.run(None, {self.name: blob})[0]
            for tid, vec in zip(ids[start:start + len(part)], features):
                norm = np.linalg.norm(vec)
                if np.isfinite(norm) and norm > 0:
                    output[tid] = vec / norm
        return output


@dataclass
class Track:
    last: float
    gid: int = 0
    vector: object = None
    count: int = 0
    floor: object = None
    floor_t: float = -math.inf

    def add(self, vector):
        if vector is None:
            return
        self.count = min(12, self.count + 1)
        if self.vector is None:
            self.vector = vector.copy()
        else:
            self.vector += (vector - self.vector) / self.count


class IdentityManager:
    def __init__(self, topology=None, threshold=0.32, margin=0.045, retention=45.0, active_s=1.0, min_samples=2):
        self.topology, self.threshold, self.margin, self.active_s = topology, threshold, margin, active_s
        self.min_samples = min_samples
        self.retention = max([retention] + ([hi for _, hi in topology.edges.values()] if topology else []))
        self.tracks = {}
        self.owners = {}
        self.current = {}
        self.next_id = 1
        self.lock = threading.Lock()

    def update(self, camera, t, ids, vectors, floor=None):
        with self.lock:
            return self._update(camera, t, ids, vectors, floor or {})

    def _update(self, camera, t, ids, vectors, floor):
        self.current[camera] = set(ids)
        for key, tr in list(self.tracks.items()):
            if t - tr.last > self.retention:
                if self.owners.get(tr.gid) == key:
                    del self.owners[tr.gid]
                del self.tracks[key]
        pending = []
        for tid in sorted(self.current[camera]):
            key = camera, tid
            tr = self.tracks.setdefault(key, Track(t))
            tr.last = max(t, tr.last)
            tr.add(vectors.get(tid))
            if floor.get(tid) is not None:
                tr.floor, tr.floor_t = np.asarray(floor[tid], dtype=float), t
            if not tr.gid and tr.count >= self.min_samples:
                pending.append(key)
        candidates = []
        for gid, key in self.owners.items():
            origin, tid = key
            dt = t - self.tracks[key].last
            if origin == camera or dt < 0 or (dt <= self.active_s and tid in self.current.get(origin, ())):
                continue
            if self.topology is None or self.topology.allows(origin, camera, dt):
                candidates.append((gid, key))
        costs = np.full((len(pending), len(candidates)), 2.0)
        for i, key in enumerate(pending):
            a = self.tracks[key].vector
            for j, (_, other) in enumerate(candidates):
                b = self.tracks[other].vector
                appearance = 1 - np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
                dest, source = self.tracks[key], self.tracks[other]
                if dest.floor_t == t and 0 <= t - source.floor_t <= 3:
                    # Короткий переход в общей системе координат, допуск на проекцию обеих ног.
                    radius = 0.6 + 2.0 * (t - source.floor_t)
                    distance = float(np.linalg.norm(dest.floor - source.floor)) / radius
                    if distance > 1:
                        continue
                    costs[i, j] = 0.7 * distance + 0.3 * appearance
                else:
                    costs[i, j] = appearance
        # Отдельный вариант «новый» для каждой строки, чтобы дальняя пара не вытеснила допустимую.
        padded = np.full((len(pending), len(candidates) + len(pending)), self.threshold + 1e-6)
        padded[:, :len(candidates)] = costs
        for i, j in zip(*linear_sum_assignment(padded)):
            key = pending[i]
            if j < len(candidates) and costs[i, j] <= self.threshold:
                alternatives = np.r_[np.delete(costs[i], j), np.delete(costs[:, j], i)]
                if np.any(alternatives < costs[i, j] + self.margin):
                    continue
                gid, old = candidates[j]
                self.tracks[old].gid = 0
            elif np.any(costs[i] <= self.threshold):
                continue
            else:
                gid = self.next_id
                self.next_id += 1
            self.tracks[key].gid = gid
            self.owners[gid] = key
        return {tid: self.tracks[camera, tid].gid or None for tid in self.current[camera]}
