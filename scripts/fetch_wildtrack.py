"""Фиксированная выборка WILDTRACK v1 с Kaggle для экспериментов CV."""
import argparse
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import numpy as np

BASE = "https://api.kaggle.com/v1/datasets/download/aryashah2k/large-scale-multicamera-detection-dataset/"


def fetch(root, relative):
    destination = root / relative
    if relative.endswith(".png"):
        destination = destination.with_suffix(".jpg")
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = BASE + quote("Wildtrack/" + relative, safe="") + "?datasetVersionNumber=1"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if data.startswith(b"PK"):
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    data = archive.read(Path(relative).name)
            if relative.endswith(".png"):
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (1080, 1920):
                    raise ValueError("Размер кадра WILDTRACK не совпал")
                image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError("Не удалось закодировать кадр")
                data = encoded.tobytes()
            else:
                json.loads(data)
            tmp = destination.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(destination)
            return
        except (OSError, ValueError, zipfile.BadZipFile):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/wildtrack"))
    args = parser.parse_args()
    paths = []
    for frame in range(0, 500, 5):
        paths.append(f"annotations_positions/{frame:08d}.json")
        paths.extend(f"Image_subsets/C{cam}/{frame:08d}.png" for cam in (1, 2))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for count, _ in enumerate(pool.map(lambda path: fetch(args.root, path), paths), 1):
            if count % 30 == 0:
                print(f"{count}/{len(paths)}", flush=True)


if __name__ == "__main__":
    main()
