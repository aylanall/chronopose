"""Компонентная диагностика. Зависшая БД не блокирует HTTP health checks."""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)


class StorageProbe:
    def __init__(self, store, clock=time.monotonic):
        self.store, self.clock = store, clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._last = None
        self._started = self.clock()
        self._ok = False

    def check_once(self):
        try:
            ok = bool(self.store.ping())
        except Exception:
            ok = False
        with self._lock:
            if self._last is None or self._ok != ok:
                log.log(logging.INFO if ok else logging.WARNING, "storage probe: ok=%s", ok)
            self._last, self._ok = self.clock(), ok

    def _run(self):
        while not self._stop.is_set():
            self.check_once()
            self._stop.wait(2)

    def start(self):
        if self.store is None or (self._thread is not None and self._thread.is_alive()):
            return
        self._stop.clear()
        with self._lock:
            self._started = self.clock()
        self._thread = threading.Thread(target=self._run, name="storage-probe", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)

    def snapshot(self):
        if self.store is None:
            return {"status": "not_configured"}
        with self._lock:
            if self._last is None:
                age = max(0.0, self.clock() - self._started)
                return {"status": "starting" if age <= 6 else "unavailable", "probe_age_s": round(age, 2)}
            age = max(0.0, self.clock() - self._last)
            return {"status": "healthy" if self._ok and age <= 6 else "unavailable",
                    "probe_age_s": round(age, 2)}


def component_health(ctx, now=None):
    now = time.monotonic() if now is None else now
    cameras = {}
    for name, camera in list(ctx.cameras.items()):
        last = camera.last_frame_at
        age = None if last is None else max(0.0, now - last)
        fresh = camera.connected and age is not None and age <= 5
        cameras[name] = {"status": "healthy" if fresh else "unavailable",
                         "frame_age_s": None if age is None else round(age, 2)}
    storage = ctx.storage_probe.snapshot()
    journal = ctx.pipeline.journal_status()
    try:
        bus = ctx.bus.health() if ctx.bus is not None else {"mode": "none", "connected": None}
    except Exception:
        bus = {"mode": "unknown", "connected": False}
    bus["status"] = ("not_configured" if bus["connected"] is None else
                     "healthy" if bus["connected"] else "unavailable")

    expected = ctx.pipeline.sync.devices
    imu = {}
    try:
        readings = ctx.imu.status() if ctx.imu is not None else {}
    except Exception:
        readings = {}
    for device in expected:
        reading = readings.get(device, {})
        imu[device] = {"status": "healthy" if reading.get("online") and not reading.get("error")
                       else "unavailable", "rate_hz": reading.get("rate_hz", 0)}
    delivery = ctx.pipeline.delivery_status()
    processing = ctx.pipeline.processing_status()
    # ESP32 сообщает online только при соединении. Без heartbeat это не доказательство здоровья.
    actuators = {a["device_id"]: {"status": "unverified" if a.get("online") else "unavailable"}
                 for a in ctx.actuator_snapshot()}
    ready = any(c["status"] == "healthy" for c in cameras.values())
    ready = ready and storage["status"] in ("healthy", "not_configured")
    ready = ready and bus["status"] in ("healthy", "not_configured")
    ready = ready and journal["status"] in ("healthy", "not_configured")
    degraded = (any(c["status"] != "healthy" for c in cameras.values())
                or any(d["status"] != "healthy" for d in imu.values())
                or any(d["status"] != "healthy" for d in delivery.values())
                or processing["status"] != "healthy"
                or journal.get("disk", {}).get("status", "healthy") != "healthy"
                or any(a["status"] != "healthy" for a in actuators.values()))
    status = "unavailable" if not ready else "degraded" if degraded else "healthy"
    return {"ok": ready, "status": status, "components": {
        "cameras": cameras, "storage": storage, "journal": journal, "bus": bus, "imu": imu,
        "actuators": actuators, "delivery": delivery, "processing": processing,
        "websocket": ctx.hub.snapshot(),
    }}
