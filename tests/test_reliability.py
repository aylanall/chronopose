"""Fault injection без физического оборудования."""
import asyncio
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.alerts.generator import make_alert
from src.api.app import Context, create_app
from src.api.hub import Hub
from src.bus import InMemoryBus
from src.contracts import Event, ImuSample
from src.events.engine import FallEngine
from src.health import StorageProbe
from src.iot.receiver import MAX_DEVICES, MAX_SAMPLES_PER_DEVICE, ImuReceiver
from src.models.preprocess import SkeletonBuffer
from src.pipeline import Pipeline
from src.reliability import DeliverySink
from src.storage import Store
from src.vision.synthetic import demo_scene


def fail(*args):
    raise RuntimeError("injected failure")


def test_health_liveness_readiness_and_recovery(monkeypatch):
    bus = InMemoryBus()
    clock = [100.0]
    imu = ImuReceiver(bus, clock=lambda: clock[0])
    store = Store("sqlite:///:memory:")
    pipe = Pipeline(bus=bus, store=store, imu=imu, devices={"phone": "cam_01"})
    ctx = Context(pipe, store, imu, bus)
    ctx.storage_probe.check_once()
    cam = SimpleNamespace(connected=True, last_frame_at=time.monotonic())
    ctx.cameras["cam_01"] = cam
    with TestClient(create_app(ctx)) as client:
        assert client.get("/api/health").json()["ok"]
        assert client.get("/health/live").status_code == 200
        report = client.get("/health/ready")
        assert report.status_code == 200 and report.json()["status"] == "degraded"
        assert report.json()["components"]["imu"]["phone"]["status"] == "unavailable"
        imu.add(ImuSample(device_id="phone", sequence=1, t_phone=0, t_server=100, acc=(0, 0, 9.8)))
        assert client.get("/health/ready").json()["status"] == "healthy"
        clock[0] += 3
        assert client.get("/health/ready").json()["status"] == "degraded"
        cam.last_frame_at = time.monotonic() - 6
        assert client.get("/health/ready").status_code == 503
        assert client.get("/health/live").status_code == 200
        cam.last_frame_at = time.monotonic()
        monkeypatch.setattr(bus, "health", lambda: {"mode": "mqtt", "connected": False})
        assert client.get("/health/ready").status_code == 503
        monkeypatch.setattr(bus, "health", lambda: {"mode": "mqtt", "connected": True})
        monkeypatch.setattr(store, "ping", fail)
        ctx.storage_probe.check_once()
        assert client.get("/health/ready").status_code == 503
        assert client.get("/health/components").json()["components"]["storage"]["status"] == "unavailable"
        monkeypatch.setattr(store, "ping", lambda: True)
        ctx.storage_probe.check_once()
        assert client.get("/health/ready").status_code == 200
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "chronopose_ready 1\n" in metrics.text
        assert 'chronopose_delivery_failed_total{sink="storage"} 0' in metrics.text
        assert "phone" not in metrics.text
    assert pipe.close()


def test_stale_database_probe_and_starting():
    clock = [0.0]
    probe = StorageProbe(SimpleNamespace(ping=lambda: True), clock=lambda: clock[0])
    assert probe.snapshot()["status"] == "starting"
    clock[0] = 7
    assert probe.snapshot()["status"] == "unavailable"
    probe.check_once()
    assert probe.snapshot()["status"] == "healthy"
    clock[0] = 14
    assert probe.snapshot()["status"] == "unavailable"


def test_failed_storage_and_listener_do_not_prevent_other_delivery():
    bus = InMemoryBus()
    got, listeners = [], []
    bus.subscribe("cps/alerts", lambda topic, payload: got.append(payload))
    pipe = Pipeline(bus=bus, store=SimpleNamespace(add=fail))
    pipe.listeners.extend([fail, listeners.append])
    for obs in demo_scene(t0=1_800_000_000).frames(14):
        pipe.on_observation(obs)
    assert len(got) == len(listeners) == 1
    assert pipe.delivery_status()["storage"]["failed"] == 1
    assert pipe.delivery_status()["listeners"]["failed"] == 1
    assert pipe.delivery_status()["bus"]["delivered"] == 1
    assert pipe.close()


def test_blocked_storage_does_not_block_camera_or_mqtt():
    entered, release, sent = threading.Event(), threading.Event(), threading.Event()

    def blocked(*args):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test release timeout")

    bus = InMemoryBus()
    bus.subscribe("cps/alerts", lambda *args: sent.set())
    pipe = Pipeline(bus=bus, store=SimpleNamespace(add=blocked), async_delivery=True)
    try:
        for obs in demo_scene(t0=1_800_000_000).frames(14):
            pipe.on_observation(obs)
        assert entered.wait(2)
        assert sent.wait(2)
        assert pipe.delivery_status()["bus"]["accepted"] == 1
        assert pipe.delivery_status()["storage"]["delivered"] == 0
        assert len(pipe.people()) == 2
    finally:
        release.set()
        assert pipe.close()


def test_bounded_sink_rejects_without_blocking_and_drains():
    entered, release = threading.Event(), threading.Event()

    def blocked(*args):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test release timeout")

    sink = DeliverySink("test", blocked, threaded=True, capacity=2)
    ev = Event(t_start=1, t_confirmed=2, confidence=0.9)
    alert = make_alert(ev)
    try:
        assert sink.submit(ev, alert)
        assert entered.wait(2)
        assert sink.submit(ev, alert)
        assert sink.submit(ev, alert)
        assert not sink.submit(ev, alert)
        report = sink.snapshot()
        assert report["queue_depth"] == 2 and report["rejected"] == 1
        assert report["status"] == "degraded"
    finally:
        release.set()
        assert sink.close()
    assert sink.snapshot()["delivered"] == 3


def test_imu_failure_falls_back_to_video():
    pipe = Pipeline(imu=SimpleNamespace(impact=fail), devices={"phone": "cam_01"})
    for obs in demo_scene(t0=1_800_000_000).frames(14):
        pipe.on_observation(obs)
    assert len(pipe.recent_alerts()) == 1
    assert pipe.recent_alerts()[0].imu_confirmed is None
    assert pipe.processing_status()["errors"]["imu"] > 0
    assert pipe.close()


def test_websocket_slow_client_and_ingress_overflow():
    async def run():
        hub = Hub(ingress_capacity=4, client_capacity=2, max_clients=2)
        hub.bind(asyncio.get_running_loop())
        slow, fast = hub.subscribe(), hub.subscribe()
        assert hub.subscribe() is None
        for n in range(3):
            hub.publish({"n": n})
            await asyncio.sleep(0)
            assert fast.get_nowait() == {"n": n}
        assert slow.get_nowait() is None
        assert hub.snapshot()["slow_clients_disconnected"] == 1
        hub.discard(slow)
        for n in range(5):
            hub.publish({"n": n})
        assert hub.snapshot()["pending"] == 4
        await asyncio.sleep(0)
        assert fast.get_nowait() is None
        assert hub.snapshot()["ingress_rejected"] == 1
        hub.discard(fast)
        assert hub.snapshot()["clients"] == 0

    asyncio.run(run())


def test_websocket_overflow_closes_connection_with_retry_code():
    async def run():
        ctx = Context(Pipeline())
        ctx.hub = Hub(ingress_capacity=4, client_capacity=1)
        incoming, outgoing = asyncio.Queue(), asyncio.Queue()
        incoming.put_nowait({"type": "websocket.connect"})
        scope = {"type": "websocket", "path": "/ws/events", "headers": [], "query_string": b"", "scheme": "ws"}
        task = asyncio.create_task(create_app(ctx)(scope, incoming.get, outgoing.put))
        assert (await asyncio.wait_for(outgoing.get(), 2))["type"] == "websocket.accept"
        assert (await asyncio.wait_for(outgoing.get(), 2))["type"] == "websocket.send"
        ctx.hub.publish({"type": "alert", "n": 1})
        ctx.hub.publish({"type": "alert", "n": 2})
        close = await asyncio.wait_for(outgoing.get(), 2)
        assert close["type"] == "websocket.close" and close["code"] == 1013
        await asyncio.wait_for(task, 2)
        assert ctx.hub.snapshot()["clients"] == 0
        assert ctx.pipeline.close()

    asyncio.run(run())


def test_memory_caps_and_subscriber_isolation():
    bus, got = InMemoryBus(), []
    bus.subscribe("test", fail)
    bus.subscribe("test", lambda topic, data: got.append(data))
    bus.publish("test", {"ok": True})
    assert got == [{"ok": True}] and bus.health()["handler_errors"] == 1
    for _ in range(2050):
        bus.publish("other", {})
    assert len(bus.published) == 2048

    imu = ImuReceiver()
    sample = ImuSample(device_id="phone", sequence=1, t_phone=0, t_server=1, acc=(0, 0, 9.8))
    for _ in range(MAX_SAMPLES_PER_DEVICE + 1):
        imu.add(sample)
    assert len(imu.samples["phone"]) == MAX_SAMPLES_PER_DEVICE
    for n in range(MAX_DEVICES):
        imu.add(sample.model_copy(update={"device_id": f"phone_{n}"}))
    assert len(imu.samples) == MAX_DEVICES and imu.rejected == 1

    buf = SkeletonBuffer()
    pose = demo_scene().observation(0, 0).people[0]
    for _ in range(513):
        buf.add(0, pose)
    assert len(buf.frames) == 512

    eng = FallEngine()
    for n in range(130):
        for i, p in enumerate([0.9, 0.9, 0.1, 0.1, 0.1, 0.1]):
            eng.step(n * 6 + i, p, True)
    assert len(eng.events) == 128
