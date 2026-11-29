"""Обезличивание перед кодированием JPEG для API и потока."""
from pathlib import Path

import cv2


class PrivatePreview:
    def __init__(self):
        self.detector = cv2.CascadeClassifier()
        # FileStorage из памяти поддерживает путь к окружению с кириллицей в Windows.
        xml = Path(cv2.data.haarcascades, "haarcascade_frontalface_default.xml").read_text(encoding="utf-8")
        storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            if not self.detector.read(storage.getFirstTopLevelNode()):
                raise ValueError("Не удалось загрузить детектор лиц OpenCV")
        finally:
            storage.release()

    def render(self, image):
        h, w = image.shape[:2]
        # Даже пропуск лица или отказ каскада не передаёт детали исходного изображения.
        coarse = cv2.resize(image, (8, 5), interpolation=cv2.INTER_AREA)
        background = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
        if self.detector.empty():
            return background
        scale = min(1.0, 480 / w)
        gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        for x, y, fw, fh in self.detector.detectMultiScale(gray, 1.15, 4, minSize=(16, 16)):
            x1, y1 = max(0, int((x - fw / 4) / scale)), max(0, int((y - fh / 4) / scale))
            x2, y2 = min(w, int((x + fw * 1.25) / scale)), min(h, int((y + fh * 1.25) / scale))
            background[y1:y2, x1:x2] = cv2.mean(image[y1:y2, x1:x2])[:3]
        return background
