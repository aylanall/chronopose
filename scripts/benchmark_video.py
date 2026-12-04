"""Offline video evaluation using production pose/tracking, Pipeline and durable outbox.

Explicit manifest labels, no training or threshold tuning. The same source frames
are processed in chronological order across profiles. No physical actuator is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from src.bus import InMemoryBus
from src.contracts import Observation
from src.outbox import EventJournal
from src.pipeline import Pipeline
from src.storage import Store
from src.vision.pose import load_estimator


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gpu_state():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw",
         "--format=csv,noheader,nounits"], text=True, timeout=5).strip().splitlines()
    if len(result) != 1:
        raise RuntimeError("expected one NVIDIA GPU; select the GPU explicitly before benchmarking")
    temp, util, mem, watts = (float(x.strip()) for x in result[0].split(","))
    return {"temperature_c": temp, "utilization_pct": util, "memory_mib": mem, "power_w": watts}


def quantiles(values):
    return {"p50_ms": float(np.percentile(values, 50)), "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99))} if values else {}


def match_events(alerts, fall, onset=None, deadline=6.0):
    times = sorted(alerts)
    if not fall:
        return {"matched": 0, "missed": 0, "unmatched_alerts": len(times), "delay_s": None}
    candidates = [i for i, t in enumerate(times) if onset is None or onset <= t <= onset + deadline]
    delay = times[candidates[0]] - onset if candidates and onset is not None else None
    return {"matched": int(bool(candidates)), "missed": int(not candidates),
            "unmatched_alerts": len(times) - int(bool(candidates)), "delay_s": delay}


def run_clip(estimator, video, entry, output, target_fps, batch, guard=None):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or expected <= 0:
        cap.release()
        raise ValueError(f"unreadable video: {entry['id']}")
    if entry.get("start_frame") is not None:
        if not 1 <= entry["start_frame"] <= entry["end_frame"] <= expected:
            cap.release()
            raise ValueError("annotation outside video")
    onset = (entry["start_frame"] - 1) / fps if entry.get("start_frame") is not None else None
    journal = EventJournal(output / (entry["id"] + ".db"))
    bus = InMemoryBus()
    store = Store("sqlite:///:memory:")
    pipe = Pipeline(bus=bus, store=store, async_delivery=True, journal=journal)
    estimator.reset()
    frame_index, selected, poses, next_t = 0, 0, 0, 0.0
    alerts, frames, pose_ms, pipeline_ms = [], [], [], []
    start = time.perf_counter()
    last_guard = start
    gpu_peak = None

    def flush():
        nonlocal poses, selected, last_guard, gpu_peak
        if not frames:
            return
        if guard and (time.perf_counter() - last_guard > 4 or selected == 0):
            state = guard()
            gpu_peak = state["temperature_c"] if gpu_peak is None else max(gpu_peak, state["temperature_c"])
            last_guard = time.perf_counter()
        tick = time.perf_counter()
        result = estimator.batch([f[2] for f in frames]) if batch > 1 else [estimator(frames[0][2], frames[0][1])]
        duration = (time.perf_counter() - tick) * 1000
        # For microbatching these are amortized per-frame costs, not latency of a live frame.
        pose_ms.extend([duration / len(frames)] * len(frames))
        for (index, t, image), people in zip(frames, result):
            selected += 1
            poses += bool(people)
            h, w = image.shape[:2]
            tick = time.perf_counter()
            obs = Observation(camera_id="video", frame_id=index, t=t, width=w, height=h, people=people)
            alerts.extend(pipe.on_observation(obs))
            pipeline_ms.append((time.perf_counter() - tick) * 1000)
        frames.clear()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_index / fps
            if t + 1e-8 >= next_t:
                frames.append((frame_index, t, frame))
                next_t = (math.floor((t + 1e-8) * target_fps) + 1) / target_fps
                if len(frames) >= batch:
                    flush()
            frame_index += 1
        flush()
        elapsed = time.perf_counter() - start
        if frame_index != expected or not selected:
            raise RuntimeError(f"decoded {frame_index} of {expected} frames")
        limit = time.monotonic() + 5
        while any(journal.stats(s)["queue_depth"] for s in ("storage", "bus")):
            if time.monotonic() >= limit:
                raise RuntimeError("pending delivery")
            time.sleep(.02)
        ids = {a.event_id for a in alerts}
        persisted = {e["id"] for e in journal.list(max(1, len(ids) + 1))}
        delivered = {e["id"] for e in store.list(max(1, len(ids) + 1))}
        published = {payload["event_id"] for topic, payload in bus.published if topic == "cps/alerts"}
        if not (ids == persisted == delivered == published):
            raise RuntimeError("event delivery mismatch")
        if any(a.imu_confirmed is not None for a in alerts):
            raise RuntimeError("unexpected IMU corroboration in video-only experiment")
    finally:
        cap.release()
        try:
            if not pipe.close():
                raise RuntimeError("pipeline did not shut down cleanly")
        finally:
            store.conn.close()
    reopened = EventJournal(output / (entry["id"] + ".db"))
    try:
        if ids != {e["id"] for e in reopened.list(max(1, len(ids) + 1))}:
            raise RuntimeError("events missing after journal reopen")
    finally:
        reopened.close()
    result = match_events([a.t for a in alerts], entry["fall"], onset)
    return {**result, "id": entry["id"], "dataset": entry["dataset"], "fall": entry["fall"],
            "source_fps": fps, "decoded": frame_index, "processed": selected,
            "pose_coverage": poses / selected, "elapsed_s": elapsed, "processed_fps": selected / elapsed,
            "pose": quantiles(pose_ms), "pipeline": quantiles(pipeline_ms),
            "gpu_peak_c": gpu_peak, "alerts": [{"t": a.t, "confidence": a.confidence} for a in alerts],
            "durable_events_verified": len(ids), "duration_s": frame_index / fps}


def evaluate(args):
    import torch

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    gpu = args.device not in ("cpu", "onnx-cpu")
    if gpu:
        state = gpu_state()
        if state["temperature_c"] > 75 or state["utilization_pct"] > 35:
            raise RuntimeError(f"GPU not cool/idle before test: {state}")

    def guard():
        state = gpu_state()
        if state["temperature_c"] >= args.stop_temp:
            raise RuntimeError(f"thermal guard stopped experiment: {state}")
        return state

    if args.device.startswith("dml:") or args.device == "onnx-cpu":
        if args.batch != 1 or args.half:
            raise ValueError("DirectML profile is static FP32 batch=1")
    elif gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; do not silently fall back to CPU")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("empty benchmark manifest")
    seen = set()
    ids = set()
    for entry in manifest:
        if (not entry["id"] or Path(entry["id"]).name != entry["id"]
                or entry["id"] in ids or type(entry["fall"]) is not bool):
            raise ValueError("invalid manifest entry")
        ids.add(entry["id"])
        path = (args.root / entry["path"]).resolve()
        if not path.is_relative_to(args.root.resolve()):
            raise ValueError("video outside dataset root")
        digest = sha(path)
        if digest != entry["sha256"] or digest in seen:
            raise ValueError("wrong or duplicate video hash")
        seen.add(digest)
        annotation = (args.root / entry["annotation"]).resolve()
        if not annotation.is_relative_to(args.root.resolve()) or sha(annotation) != entry["annotation_sha256"]:
            raise ValueError("annotation checksum mismatch")

    args.output.mkdir(parents=True, exist_ok=False)
    tracker = load_estimator(str(args.model), device=args.device, imgsz=args.imgsz, half=args.half)
    warm = cv2.VideoCapture(str(args.root / manifest[0]["path"]))
    try:
        ok, image = warm.read()
        if not ok:
            raise RuntimeError("warmup frame unavailable")
        for _ in range(3):
            if args.batch > 1:
                tracker.batch([image] * args.batch)
            else:
                tracker(image, 0)
    finally:
        warm.release()
    report = {"scope": "staged video, no IMU, isolated outbox and in-memory transport",
              "profile": {"device": args.device, "imgsz": args.imgsz, "half": args.half,
                          "batch": args.batch, "target_fps": args.fps},
              "model_sha256": sha(args.model), "manifest_sha256": sha(args.manifest),
              "torch": torch.__version__, "cuda": torch.version.cuda, "clips": [], "complete": False}
    try:
        for entry in manifest:
            row = run_clip(tracker, args.root / entry["path"], entry, args.output, args.fps, args.batch,
                           guard if gpu else None)
            report["clips"].append(row)
            print(json.dumps(row), flush=True)
            (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["complete"] = True
    finally:
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("processed FPS", sum(r["processed"] for r in report["clips"]) /
          sum(r["elapsed_s"] for r in report["clips"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--batch", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--stop-temp", type=float, default=82)
    args = parser.parse_args()
    if not 1 <= args.fps <= 30 or args.imgsz < 32 or args.imgsz % 32 or not 65 <= args.stop_temp <= 82:
        parser.error("invalid fps, image size or conservative temperature limit")
    if args.half and args.device == "cpu":
        parser.error("CPU FP16 profile is not supported")
    evaluate(args)


if __name__ == "__main__":
    main()
