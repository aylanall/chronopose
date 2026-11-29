"""Задержка YOLO + ByteTrack и память на реальных полных кадрах одного ракурса."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from src.vision.pose import load_estimator

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    parser.add_argument("--model", default="models/yolo26n-pose.pt")
    parser.add_argument("--root", type=Path, default=Path("data/wildtrack/Image_subsets/C1"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dml = args.device.startswith("dml:")
    gpu = torch.device("cuda", int(args.device)) if args.device.isdecimal() else None
    name = torch.cuda.get_device_name(gpu) if gpu else "CPU"
    if dml:
        import pynvml as nvml

        from scripts.bench_directml import adapters

        name = dict((i, n) for i, n, _ in adapters())[int(args.device.split(":")[1])]
        nvml.nvmlInit()
        handle = next(h for h in (nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount()))
                      if nvml.nvmlDeviceGetName(h) == name)
        baseline = nvml.nvmlDeviceGetMemoryInfo(handle).used
        peak = baseline
    estimator = load_estimator(args.model, imgsz=args.imgsz, device=args.device)
    paths = sorted(args.root.glob("*.jpg"))
    if len(paths) < 10:
        parser.error("Нужно минимум 10 полных кадров")
    estimator(cv2.imread(str(paths[0])), 0)
    if gpu:
        torch.cuda.synchronize(gpu)
        torch.cuda.reset_peak_memory_stats(gpu)
    timings, people = [], 0
    for n, path in enumerate(paths):
        img = cv2.imread(str(path))
        start = perf_counter()
        poses = estimator(img, n / 2)
        if gpu:
            torch.cuda.synchronize(gpu)
        timings.append(perf_counter() - start)
        people += len(poses)
        if dml:
            peak = max(peak, nvml.nvmlDeviceGetMemoryInfo(handle).used)
    details = {"device": name, "torch": torch.__version__, "cuda": torch.version.cuda, "imgsz": args.imgsz,
               "frames": len(paths), "person_observations": people, "fps": 1 / np.mean(timings),
               "p50_ms": np.median(timings)*1000, "p95_ms": np.percentile(timings, 95)*1000,
               "peak_reserved_MiB": torch.cuda.max_memory_reserved(gpu) / 2**20 if gpu else None,
               "peak_allocated_MiB": torch.cuda.max_memory_allocated(gpu) / 2**20 if gpu else None}
    if dml:
        details.update(provider="DirectML", driver=nvml.nvmlSystemGetDriverVersion(),
                       board_baseline_MiB=baseline / 2**20, board_peak_MiB=peak / 2**20)
        nvml.nvmlShutdown()
    print(details)
    args.output.write_text(json.dumps(details, indent=2) + "\n")
