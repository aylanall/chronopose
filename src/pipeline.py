"""Сквозной конвейер MVP (SCRUM-86): кадр → поза → окна 2 с → действие → слияние с IMU → событие → оповещение.

Конвейер не знает, откуда пришло наблюдение (телефон, файл, синтетика) и куда уходит
оповещение (MQTT для ESP32, база, WebSocket демо-панели) — это задаётся снаружи.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

from src.alerts.generator import make_alert
from src.contracts import ActionPrediction, Alert, Event, Observation
from src.events.engine import FallEngine
from src.fusion.late import fuse
from src.fusion.sync import WindowSync
from src.models.classifier import Classifier, RuleClassifier
from src.models.preprocess import SkeletonBuffer, features
from src.outbox import DurableSink
from src.reliability import DeliverySink
from src.telemetry import measured, operation

log = logging.getLogger("pipeline")


@dataclass
class TrackState:
    buffer: SkeletonBuffer = field(default_factory=SkeletonBuffer)
    engine: FallEngine = field(default_factory=FallEngine)
    label: str = "stand"
    probs: Dict[str, float] = field(default_factory=dict)
    last_t: float = 0.0
    fused: Optional[dict] = None
    person: str = "?"
    global_id: Optional[int] = None
    floor_xy_m: Optional[Tuple[float, float]] = None


class Pipeline:
    def __init__(self, bus=None, store=None, imu=None, devices: Optional[Dict[str, str]] = None,
                 classifier: Optional[Classifier] = None, zones: Optional[Dict[str, str]] = None,
                 window_s: float = 2.0, hop_s: float = 0.5, forget_s: float = 5.0,
                 async_delivery: bool = False, delivery_capacity: int = 256,
                 history_capacity: int = 512, journal=None) -> None:
        if delivery_capacity < 1 or history_capacity < 1:
            raise ValueError("capacities must be positive")
        self.bus, self.store = bus, store
        self.journal = journal
        self._durability_failed = threading.Event()
        self.classifier = classifier or RuleClassifier()
        self.sync = WindowSync(imu, devices or {})
        self.zones = zones or {}
        self.window_s, self.hop_s, self.forget_s = window_s, hop_s, forget_s
        self.tracks: Dict[Tuple[str, int], TrackState] = {}
        self.next_eval: Dict[str, float] = {}
        self.last_obs: Dict[str, Observation] = {}
        self.alerts: Deque[Alert] = deque(maxlen=history_capacity)
        self.listeners: List[Callable[[Alert], None]] = []
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._history_lock = threading.Lock()
        self._processing_errors = {"imu": 0, "classifier": 0, "track_capacity": 0}
        self._last_processing_error = None
        handlers = {"listeners": self._notify_listeners}
        if store is not None:
            handlers["storage"] = store.add
        if bus is not None:
            handlers["bus"] = lambda ev, alert: bus.publish("cps/alerts", alert.model_dump())
        self._durable_sinks = {}
        if journal is not None:
            if not async_delivery:
                raise ValueError("durable journal requires asynchronous delivery")
            self.alerts.extend(journal.recent_alerts(history_capacity))
            if bus is not None:
                handlers["bus"] = lambda ev, alert: bus.publish_confirmed("cps/alerts", alert.model_dump())
            for name in ("storage", "bus"):
                if name in handlers:
                    self._durable_sinks[name] = DurableSink(journal, name, handlers.pop(name))
        self._sinks = {name: DeliverySink(name, handler, threaded=async_delivery, capacity=delivery_capacity)
                       for name, handler in handlers.items()}

    @measured("observation")
    def on_observation(self, obs: Observation) -> List[Alert]:
        with self._lock:
            if self._durability_failed.is_set():
                raise RuntimeError("event persistence failed; restart after storage repair")
            events = self._on_observation(obs)
            pairs = [(ev, make_alert(ev)) for ev in events]
            if self.journal is not None and pairs:
                try:
                    # Локальный COMMIT предшествует публикации и возврату принятого события.
                    self.journal.record(pairs, tuple(self._durable_sinks))
                except Exception:
                    self._durability_failed.set()
                    log.critical("event persistence failed; event not accepted", exc_info=True)
                    raise
            with self._history_lock:
                self.alerts.extend(alert for _, alert in pairs)
        # Внешние потребители никогда не вызываются под блокировкой треков.
        for ev, alert in pairs:
            log.warning("event detected: event_id=%s camera=%s", ev.id, ev.camera_id)
            for sink in self._sinks.values():
                sink.submit(ev, alert)
        if pairs:
            for sink in self._durable_sinks.values():
                sink.wake()
        return [alert for _, alert in pairs]

    def camera_disconnected(self, camera_id: str) -> None:
        with self._lock:
            self.last_obs.pop(camera_id, None)
            self.next_eval.pop(camera_id, None)
            for key in [k for k in self.tracks if k[0] == camera_id]:
                del self.tracks[key]

    def _on_observation(self, obs: Observation) -> List[Event]:
        cam = obs.camera_id
        self.last_obs[cam] = obs
        for key in [k for k, st in self.tracks.items() if k[0] == cam and obs.t - st.last_t > self.forget_s]:
            del self.tracks[key]
        active = sum(c == cam for c, _ in self.tracks)
        for p in obs.people:
            key = (cam, p.track_id)
            if key not in self.tracks:
                if active >= 128:
                    self._processing_failure("track_capacity")
                    continue
                self.tracks[key] = TrackState()
                active += 1
            st = self.tracks[key]
            st.buffer.add(obs.t, p)
            st.last_t = obs.t
            st.person, st.global_id, st.floor_xy_m = p.person_label, p.global_id, p.floor_xy_m
        if obs.t < self.next_eval.get(cam, obs.t):
            return []
        self.next_eval[cam] = obs.t + self.hop_s
        out = []
        for (c, tid), st in self.tracks.items():
            if c != cam or obs.t - st.last_t > self.hop_s:
                continue
            f = features(st.buffer.window(obs.t, self.window_s), self.window_s)
            if f is None or f["coverage"] < 0.6:
                continue
            try:
                with operation("classifier"):
                    pred = ActionPrediction(camera_id=cam, track_id=tid, t_start=obs.t - self.window_s, t_end=obs.t,
                                            probs=self.classifier.predict_proba(f))
                st.label, st.probs = pred.label, pred.probs
            except Exception:
                self._processing_failure("classifier")
                # Не подтверждаем падение через пробел в невалидных окнах.
                st.engine = FallEngine() if st.engine.state == "SUSPECTED" else st.engine
                continue
            try:
                imu_peak = self.sync.imu_peak(pred)
            except Exception:
                self._processing_failure("imu")
                imu_peak = None
            with operation("fusion"):
                fw = fuse(pred, imu_peak)
            st.fused = fw.model_dump()
            ev = st.engine.step(fw.t_end, fw.p_fall, fw.imu_peak, person=st.person, camera_id=cam,
                                zone=self.zones.get(cam, "A"))
            if ev is not None:
                out.append(ev)
        return out

    def _notify_listeners(self, ev: Event, alert: Alert) -> None:
        failed = False
        for cb in tuple(self.listeners):
            try:
                cb(alert)
            except Exception:
                failed = True
                log.exception("alert listener failed: event_id=%s", ev.id)
        if failed:
            raise RuntimeError("one or more alert listeners failed")

    def recent_alerts(self, limit: int = 10) -> List[Alert]:
        with self._history_lock:
            return list(self.alerts)[-limit:] if limit > 0 else []

    def _processing_failure(self, kind: str) -> None:
        with self._stats_lock:
            self._processing_errors[kind] += 1
            count = self._processing_errors[kind]
            self._last_processing_error = time.monotonic()
        if count == 1 or count % 100 == 0:
            log.error("pipeline component failure: component=%s count=%d", kind, count)

    def processing_status(self) -> dict:
        with self._stats_lock:
            recent = self._last_processing_error is not None and time.monotonic() - self._last_processing_error < 5
            return {"status": "degraded" if recent else "healthy", "errors": dict(self._processing_errors)}

    def delivery_status(self) -> dict:
        return {name: sink.snapshot() for name, sink in {**self._sinks, **self._durable_sinks}.items()}

    def journal_status(self) -> dict:
        if self.journal is None:
            return {"status": "not_configured"}
        if self._durability_failed.is_set():
            return {"status": "unavailable"}
        return self.journal.health()

    def close(self) -> bool:
        results = [sink.close() for sink in (*self._sinks.values(), *self._durable_sinks.values())]
        stopped = all(results)
        if stopped and self.journal is not None:
            self.journal.close()
        return stopped

    def people(self, camera_id: Optional[str] = None) -> List[dict]:
        with self._lock:
            return [{"camera_id": c, "track_id": tid, "person": st.person, "action": st.label,
                     "global_id": st.global_id, "floor_xy_m": st.floor_xy_m,
                     "probs": {k: round(v, 3) for k, v in st.probs.items()}, "state": st.engine.state,
                     "last_seen": st.last_t, "fused": st.fused}
                    for (c, tid), st in sorted(self.tracks.items()) if camera_id in (None, c)]

    def labels(self, camera_id: str) -> Tuple[Dict[int, str], set]:
        with self._lock:
            labels = {tid: st.label for (c, tid), st in self.tracks.items() if c == camera_id}
            alarm = {tid for (c, tid), st in self.tracks.items() if c == camera_id and st.engine.state == "ALERT_SENT"}
            return labels, alarm
