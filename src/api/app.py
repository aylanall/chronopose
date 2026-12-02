"""REST API, WebSocket и демо-панель (SCRUM-76, 77, 78, 79).

GET  /                         демо-панель (web/index.html)
GET  /api/health               живо ли приложение
GET  /api/cameras              камеры: источник, связь, кадры в секунду
GET  /api/cameras/{id}/stream  видео со скелетами (MJPEG, вставляется в <img>)
GET  /api/cameras/{id}/snapshot.jpg
GET  /api/people               люди в кадре: действие, вероятности, состояние движка
GET  /api/events?limit=50      журнал событий
GET  /api/events/{id}
GET  /api/sensors              телефоны-IMU и ESP32
WS   /ws/events                живые оповещения
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from opentelemetry.trace import Status, StatusCode

from src.api.hub import Hub
from src.api.security import OperatorBoundary, settings
from src.health import StorageProbe, component_health
from src.metrics import render_metrics
from src.telemetry import operation, record_http_status

WEB = Path(__file__).resolve().parents[2] / "web"
log = logging.getLogger(__name__)


class Context:
    """Всё, что нужно API: конвейер, журнал, приёмник IMU, камеры, состояния ESP32."""

    def __init__(self, pipeline, store=None, imu=None, bus=None) -> None:
        self.pipeline, self.store, self.imu, self.bus = pipeline, store, imu, bus
        self.cameras: Dict[str, object] = {}      # id → CameraRunner
        self.actuators: Dict[str, dict] = {}
        self.hub = Hub()
        self.storage_probe = StorageProbe(store)
        self._actuator_lock = threading.Lock()
        self.started = time.monotonic()
        pipeline.listeners.append(lambda alert: self.hub.publish({"type": "alert", "alert": alert.model_dump()}))
        if bus is not None:
            bus.subscribe("cps/actuators/+/status", self._actuator)
            bus.subscribe("cps/actuators/+/ack", self._actuator)

    def _actuator(self, topic: str, payload: dict) -> None:
        dev, kind = topic.split("/")[2], topic.split("/")[3]
        with self._actuator_lock:
            if dev not in self.actuators and len(self.actuators) >= 64:
                return
            a = self.actuators.setdefault(dev, {"device_id": dev})
            value = payload.get("raw", payload)
            a["last_" + kind] = value
            a["last_seen"] = time.time()
            if kind == "status":
                a["online"] = value == "online"

    def actuator_snapshot(self):
        with self._actuator_lock:
            return [dict(a) for a in self.actuators.values()]


def create_app(ctx: Context) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx.hub.bind(asyncio.get_running_loop())
        ctx.storage_probe.start()
        try:
            yield
        finally:
            ctx.hub.unbind()
            ctx.storage_probe.stop()

    app = FastAPI(title="chronopose", version="0.1.0", lifespan=lifespan)
    security = settings()
    app.add_middleware(OperatorBoundary, **security)

    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        # Метрики не включают собственный scrape; путь с ID никогда не записывается.
        if request.url.path == "/metrics":
            return await call_next(request)
        with operation("http.request") as span:
            try:
                response = await call_next(request)
            except Exception:
                record_http_status(500)
                raise
            record_http_status(response.status_code)
            route = getattr(request.scope.get("route"), "path", "unmatched")
            span.set_attribute("http.route", route)
            span.set_attribute("http.request.method", request.method)
            span.set_attribute("http.response.status_code", response.status_code)
            if response.status_code >= 500:
                span.set_status(Status(StatusCode.ERROR))
                log.warning("HTTP failure: route=%s status=%s", route, response.status_code)
            return response

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/health")  # обратная совместимость: это liveness
    @app.get("/health/live")
    async def health():
        return {"ok": True, "uptime_s": round(time.monotonic() - ctx.started, 1)}

    @app.get("/health/ready")
    async def readiness():
        result = component_health(ctx)
        # With operator authentication enabled, anonymous probes expose no device IDs.
        public = {k: result[k] for k in ("ok", "status")} if security["password"] else result
        return JSONResponse(public, status_code=200 if result["ok"] else 503)

    @app.get("/health/components")
    async def components():
        return component_health(ctx)

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        data = render_metrics(component_health(ctx), time.monotonic() - ctx.started)
        return Response(data, media_type="text/plain; version=0.0.4; charset=utf-8")

    def camera(cam_id: str):
        cam = ctx.cameras.get(cam_id)
        if cam is None:
            raise HTTPException(404, f"нет камеры {cam_id}")
        return cam

    @app.get("/api/cameras")
    def cameras() -> List[dict]:
        return [c.info() for c in ctx.cameras.values()]

    @app.get("/api/cameras/{cam_id}/snapshot.jpg")
    def snapshot(cam_id: str):
        jpeg = camera(cam_id).jpeg
        if jpeg is None:
            raise HTTPException(503, "кадров ещё нет")
        return Response(jpeg, media_type="image/jpeg")

    @app.get("/api/cameras/{cam_id}/stream")
    async def stream(cam_id: str):
        cam = camera(cam_id)

        async def frames():
            last = None
            while True:
                jpeg = cam.jpeg
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(1 / 20)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/people")
    def people(camera_id: Optional[str] = None):
        return ctx.pipeline.people(camera_id)

    @app.get("/api/events")
    def events(limit: int = 50):
        limit = min(max(limit, 1), 500)
        if ctx.pipeline.journal is not None:
            local = ctx.pipeline.journal.list(limit)
            # Новые события доступны из локального журнала даже при отказе внешней БД.
            legacy = []
            if ctx.store is not None and ctx.storage_probe.snapshot()["status"] == "healthy":
                try:
                    legacy = ctx.store.list(limit)
                except Exception:
                    log.warning("legacy event store unavailable")
            unique = {row["id"]: row for row in legacy + local}
            return sorted(unique.values(), key=lambda row: row["t_confirmed"], reverse=True)[:limit]
        if ctx.store is not None:
            return ctx.store.list(limit)
        return [a.model_dump() for a in reversed(ctx.pipeline.recent_alerts(limit))]

    @app.get("/api/events/{event_id}")
    def event(event_id: str):
        if ctx.pipeline.journal is not None:
            local = ctx.pipeline.journal.get(event_id)
            if local is not None:
                return local
            if ctx.store is not None and ctx.storage_probe.snapshot()["status"] != "healthy":
                raise HTTPException(503, "исторический журнал временно недоступен")
        ev = ctx.store.get(event_id) if ctx.store is not None else None
        if ev is None:
            raise HTTPException(404, "событие не найдено")
        return ev

    @app.get("/api/sensors")
    def sensors():
        return {"imu": list(ctx.imu.status().values()) if ctx.imu is not None else [],
                "actuators": ctx.actuator_snapshot()}

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket):
        ctx.hub.bind(asyncio.get_running_loop())
        q = ctx.hub.subscribe()
        if q is None:
            await ws.close(code=1013)
            return
        tasks = []
        slow = False

        async def send_alerts():
            while True:
                message = await q.get()
                q.task_done()
                if message is None:
                    return True
                await asyncio.wait_for(ws.send_json(message), timeout=5)

        async def wait_disconnect():
            while True:
                if (await ws.receive())["type"] == "websocket.disconnect":
                    return False

        try:
            await ws.accept()
            hello = {"type": "hello", "recent": [a.model_dump() for a in ctx.pipeline.recent_alerts()]}
            await asyncio.wait_for(ws.send_json(hello), timeout=5)
            tasks = [asyncio.create_task(send_alerts()), asyncio.create_task(wait_disconnect())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                slow = task.result() or slow
        except asyncio.TimeoutError:
            ctx.hub.record_timeout()
            slow = True
        except WebSocketDisconnect:
            pass
        finally:
            ctx.hub.discard(q)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if slow:
                try:
                    await asyncio.wait_for(ws.close(code=1013), timeout=1)
                except (RuntimeError, WebSocketDisconnect, asyncio.TimeoutError):
                    pass

    return app
