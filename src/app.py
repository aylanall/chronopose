"""Запуск MVP одной командой.

Демо без железа (синтетическая камера и телефон, MQTT не нужен):
    python -m src.app --synthetic
Реальная система (телефон-камера, телефон-IMU через мост, Mosquitto):
    python -m src.app --camera http://192.168.1.21:8080/video --mqtt localhost --device imu_001
Панель: http://localhost:8000
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from typing import Optional

from src.api.app import Context, create_app
from src.bus import InMemoryBus, MqttBus
from src.contracts import Observation
from src.iot.receiver import ImuReceiver
from src.logging_config import configure_logging
from src.models.classifier import load_classifier
from src.outbox import EventJournal
from src.pipeline import Pipeline
from src.storage import Store
from src.telemetry import configure_tracing, shutdown_tracing
from src.vision.draw import action_label, draw_overlay
from src.vision.floor import FloorPlane
from src.vision.identity import Appearance, IdentityManager, Topology
from src.vision.privacy import PrivatePreview

log = logging.getLogger("app")


class CameraRunner:
    """Поток одной камеры: кадр → поза → конвейер → кадр со скелетами для панели."""

    def __init__(self, camera_id: str, pipeline: Pipeline, source: Optional[str] = None, synthetic: bool = False,
                 model: str = "yolo26n-pose.pt", fps: float = 15.0, scene_period: float = 20.0,
                 identity=None, reid_weights=None, floor=None, vision_device=None,
                 imgsz=640, shared_floor=False) -> None:
        self.id, self.pipeline, self.source, self.synthetic = camera_id, pipeline, source, synthetic
        self.model, self.target_fps, self.scene_period = model, fps, scene_period
        self.identity, self.reid_weights, self.floor = identity, reid_weights, floor
        self.vision_device, self.imgsz = vision_device, imgsz
        self.shared_floor = shared_floor
        self.preview = None if synthetic else PrivatePreview()
        self.jpeg: Optional[bytes] = None
        self.last_frame_at: Optional[float] = None
        self.fps = 0.0
        self.connected = False
        self.cycle_start = time.time()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"camera-{camera_id}", daemon=True)

    def info(self) -> dict:
        last = self.pipeline.last_obs.get(self.id)
        return {"id": self.id, "source": "synthetic" if self.synthetic else "configured",
                "connected": self.connected, "fps": round(self.fps, 1),
                "people": len(last.people) if last else 0}

    def start(self) -> CameraRunner:
        self.thread.start()
        return self

    def _publish_frame(self, img, obs: Observation) -> None:
        import cv2

        if self.preview is not None:
            img = self.preview.render(img)
        labels, alarm = self.pipeline.labels(self.id)
        draw_overlay(img, obs, {k: action_label(v) for k, v in labels.items()}, alarm)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.jpeg = buf.tobytes()
            self.last_frame_at = time.monotonic()

    def _run(self) -> None:
        try:
            self._run_synthetic() if self.synthetic else self._run_camera()
        except Exception:  # поток камеры не должен молча умирать
            log.exception("камера %s остановилась", self.id)
        finally:
            self.connected, self.jpeg, self.fps = False, None, 0.0
            self.pipeline.camera_disconnected(self.id)

    def stop(self):
        self._stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5)

    def _run_synthetic(self) -> None:
        from src.vision.synthetic import demo_scene

        self.connected = True
        frame_id, n, t_win = 0, 0, time.time()
        while not self._stop.is_set():
            self.cycle_start = time.time()
            scene = demo_scene(t0=self.cycle_start, fall_at=6.0)
            scene.camera_id = self.id
            while (t := time.time() - self.cycle_start) < self.scene_period and not self._stop.is_set():
                obs = scene.observation(frame_id, t)
                frame_id += 1
                self.pipeline.on_observation(obs)
                self._publish_frame(scene.render(obs), obs)
                n += 1
                if time.time() - t_win >= 2:
                    self.fps, n, t_win = n / (time.time() - t_win), 0, time.time()
                time.sleep(max(0.0, 1 / self.target_fps - (time.time() - self.cycle_start - t)))

    def _run_camera(self) -> None:
        from src.vision.capture import VideoSource
        from src.vision.pose import load_estimator

        estimator = load_estimator(self.model, device=self.vision_device, imgsz=self.imgsz)
        appearance = Appearance(self.reid_weights) if self.reid_weights else None
        src = VideoSource(self.source).start()
        try:
            self._consume(src, estimator, appearance)
        finally:
            src.stop()

    def _consume(self, src, estimator, appearance):
        last_id, n, t_win = -1, 0, time.time()
        lost, last_t, offset, highest = False, None, 0, 0
        while not self._stop.is_set():
            frame, t, fid = src.latest()
            self.connected = src.connected
            if not self.connected:
                self.jpeg, self.fps = None, 0.0
                if not lost and last_t is not None:
                    self.pipeline.camera_disconnected(self.id)
                    if self.identity is not None:
                        self.identity.update(self.id, last_t, [], {})
                lost = last_t is not None
            if not self.connected or frame is None or fid == last_id:
                time.sleep(0.005)
                continue
            last_id = fid
            if lost or (last_t is not None and t - last_t > self.pipeline.forget_s):
                estimator.reset()
                offset = highest
            lost, last_t = False, t
            h, w = frame.shape[:2]
            obs = Observation(camera_id=self.id, frame_id=fid, t=t, width=w, height=h, people=estimator(frame, t))
            for person in obs.people:
                person.track_id += offset
                highest = max(highest, person.track_id)
            if self.floor is not None:
                for person in obs.people:
                    feet = [(x, y) for x, y, c in person.keypoints[15:17] if c >= 0.5]
                    if feet:
                        contact = max(feet, key=lambda point: point[1])
                        person.floor_xy_m = self.floor.project(contact, (w, h))
            if self.identity is not None:
                vectors = appearance.vectors(frame, obs.people)
                floor = {p.track_id: p.floor_xy_m for p in obs.people} if self.shared_floor else None
                ids = self.identity.update(self.id, t, [p.track_id for p in obs.people], vectors, floor)
                for person in obs.people:
                    person.identity_enabled, person.global_id = True, ids[person.track_id]
            self.pipeline.on_observation(obs)
            self._publish_frame(frame, obs)
            n += 1
            if time.time() - t_win >= 2:
                self.fps, n, t_win = n / (time.time() - t_win), 0, time.time()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="chronopose MVP")
    p.add_argument("--camera", help="URL IP Webcam, путь к видео или номер веб-камеры")
    p.add_argument("--camera-id", default="cam_01")
    p.add_argument("--extra-camera", action="append", default=[], metavar="ID=SOURCE")
    p.add_argument("--vision-device", help="Устройство YOLO, например cpu, 0 для CUDA или dml:1 для DirectML")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--reid-weights", help="Локальный OSNet ONNX")
    p.add_argument("--topology", help="YAML переходов между камерами")
    p.add_argument("--floor", action="append", default=[], metavar="ID=JSON")
    p.add_argument("--shared-floor", action="store_true", help="Калибровки камер используют общую систему метров")
    p.add_argument("--zone", default="A")
    p.add_argument("--synthetic", action="store_true", help="синтетическая камера и телефон, железо не нужно")
    p.add_argument("--mqtt", help="адрес Mosquitto; без него шина в памяти")
    p.add_argument("--simulate-imu", action="store_true", help="с --synthetic публиковать синтетический IMU и в MQTT")
    p.add_argument("--device", default="imu_001", help="телефон-IMU, привязанный к камере")
    p.add_argument("--classifier", default="rules", choices=["rules", "forest"])
    p.add_argument(
        "--calibration",
        default=None,
        help="JSON-файл Temperature Scaling для Random Forest",
    )
    p.add_argument("--model", default="yolo26n-pose.pt")
    p.add_argument("--db", default=None, help="sqlite:///data/chronopose.db или postgresql://…")
    p.add_argument("--journal", default=os.environ.get("EVENT_JOURNAL", "data/event-journal.db"),
                   help="путь к постоянному локальному журналу событий")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    if a.calibration and a.classifier != "forest":
        p.error("--calibration можно использовать только вместе с --classifier forest")
    if not a.synthetic and not a.camera:
        p.error("нужен --camera или --synthetic")
    if a.simulate_imu and not a.synthetic:
        p.error("--simulate-imu требует --synthetic")
    sources = {a.camera_id: a.camera}
    floors = {}
    for spec in a.extra_camera:
        name, sep, source = spec.partition("=")
        if not sep or not name or not source or name in sources:
            p.error("для --extra-camera нужен уникальный ID=SOURCE")
        sources[name] = source
    for spec in a.floor:
        name, sep, path = spec.partition("=")
        if not sep or name not in sources or name in floors:
            p.error("для --floor нужен настроенный ID=JSON")
        floors[name] = FloorPlane.load(path)
    if a.topology and not a.reid_weights:
        p.error("--topology требует --reid-weights")
    if a.shared_floor and (not a.reid_weights or len(floors) < 2):
        p.error("--shared-floor требует --reid-weights и калибровок как минимум двух камер")
    if a.synthetic and (a.camera or len(sources) > 1 or a.reid_weights or floors):
        p.error("для синтетического демо задайте --synthetic отдельно от настроек камер")
    if a.imgsz < 32:
        p.error("--imgsz должен быть не меньше 32")
    topology = Topology.load(a.topology) if a.topology else None
    if topology and any(name not in sources for edge in topology.edges for name in edge):
        p.error("в топологии есть неизвестная камера")
    identity = IdentityManager(topology) if a.reid_weights else None
    configure_logging()
    configure_tracing()
    if not os.environ.get("CHRONOPOSE_OPERATOR_PASSWORD"):
        logging.getLogger(__name__).warning("operator authentication disabled: trusted lab network only")

    bus = MqttBus(a.mqtt, client_id="chronopose-server") if a.mqtt else InMemoryBus()
    imu = ImuReceiver(bus)
    journal = EventJournal(a.journal)
    store = Store(a.db, lazy=True)
    pipe = Pipeline(bus=bus, store=store, imu=imu, devices={a.device: a.camera_id},
                    classifier=load_classifier(
                        a.classifier,
                        calibration_path=a.calibration,
                    ), zones={a.camera_id: a.zone}, async_delivery=True,
                    journal=journal)
    ctx = Context(pipe, store, imu, bus)
    for name, source in sources.items():
        ctx.cameras[name] = CameraRunner(name, pipe, source, synthetic=a.synthetic, model=a.model,
                                         identity=identity, reid_weights=a.reid_weights, floor=floors.get(name),
                                         vision_device=a.vision_device, imgsz=a.imgsz,
                                         shared_floor=a.shared_floor).start()
    if a.synthetic and (not a.mqtt or a.simulate_imu):
        threading.Thread(target=_simulate_phone, args=(bus, a.device, ctx.cameras[a.camera_id]), daemon=True).start()

    import uvicorn

    try:
        uvicorn.run(create_app(ctx), host=a.host, port=a.port, log_level="warning", log_config=None, access_log=False)
    finally:
        for camera in ctx.cameras.values():
            camera.stop()
        if pipe.close():
            bus.close()
        shutdown_tracing()


def _simulate_phone(bus, device: str, cam: CameraRunner) -> None:
    """Синхронизирует телеметрию IMU с каждым циклом синтетической камеры."""
    from src.iot.simulator import samples

    while not cam._stop.is_set():
        start = cam.cycle_start
        for s in samples(device, t0=start, duration=cam.scene_period, fall_at=6.3):
            if cam.cycle_start != start or cam._stop.wait(max(0.0, s.t_server - time.time())):
                break
            bus.publish(f"cps/imu/{device}/telemetry", s.model_dump())
        while cam.cycle_start == start and not cam._stop.wait(0.05):
            pass


if __name__ == "__main__":
    main()
