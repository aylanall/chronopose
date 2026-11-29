"""Плоскость пола в метрах. Проецируем только внутри проверенной области."""
import json
from pathlib import Path

import cv2
import numpy as np


class FloorPlane:
    def __init__(self, config):
        self.size = np.array(config["image_size"], dtype=float)
        points = np.asarray(config["fit"], dtype=float)
        check = np.asarray(config["check"], dtype=float)
        if (self.size.shape != (2,) or not np.isfinite(self.size).all() or not np.all(self.size > 0) or points.ndim != 2
                or points.shape[1] != 4 or len(points) < 4 or check.ndim != 2
                or check.shape[1] != 4 or len(check) < 1 or not np.isfinite(np.r_[points, check]).all()):
            raise ValueError("Нужны размеры кадра и пары u, v, X, Y для подгонки и контроля")
        if set(map(tuple, points[:, :2])) & set(map(tuple, check[:, :2])):
            raise ValueError("Контрольные точки должны быть отложены")
        self.hull = cv2.convexHull(points[:, :2].astype(np.float32))
        self.matrix, _ = cv2.findHomography(points[:, :2], points[:, 2:], method=0)
        if self.matrix is None or not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) < 3:
            raise ValueError("Вырожденная гомография")
        predicted = cv2.perspectiveTransform(check[:, None, :2].copy(), self.matrix)[:, 0, :]
        self.errors = np.linalg.norm(predicted - check[:, 2:], axis=1)
        if not np.all(self.errors < 0.30):
            raise ValueError(f"Максимальная контрольная ошибка {max(self.errors):.3f} м")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def project(self, pixel, size):
        factor = self.size / size
        if not np.isclose(factor[0], factor[1], rtol=0.002):
            return None
        point = np.asarray(pixel, dtype=float) * factor
        if cv2.pointPolygonTest(self.hull, tuple(point), False) < 0:
            return None
        result = cv2.perspectiveTransform(point.reshape(1, 1, 2), self.matrix)[0, 0]
        return tuple(map(float, result))
