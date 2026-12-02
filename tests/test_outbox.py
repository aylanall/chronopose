"""Сохранность после принудительного завершения процесса, отказов и повторов."""
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.alerts.generator import make_alert
from src.api.app import Context, create_app
from src.bus import InMemoryBus, MqttBus
from src.contracts import Event
from src.outbox import DurableSink, EventJournal
from src.pipeline import Pipeline
from src.storage import Store
from src.vision.synthetic import demo_scene


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    assert predicate(), "condition not reached"


def pair(event_id="test-event"):
    event = Event(id=event_id, t_start=1, t_confirmed=2, confidence=0.9)
    return event, make_alert(event)


def test_atomic_record_idempotent_and_collision(tmp_path):
    journal = EventJournal(tmp_path / "events.db")
    event, alert = pair()
    journal.record([(event, alert)], ("storage", "bus"))
    journal.record([(event, alert)], ("storage", "bus"))
    assert journal.stats("storage")["queue_depth"] == 1
    assert journal.stats("bus")["queue_depth"] == 1
    other = event.model_copy(update={"confidence": 0.8})
    with pytest.raises(ValueError, match="collision"):
        journal.record([pair("new-event"), (other, make_alert(other))], ("storage",))
    assert journal.get("new-event") is None
    assert journal.get(event.id)["confidence"] == 0.9
    journal.close()


def test_killed_process_recovers_pending_and_committed_events(tmp_path):
    path, marker = tmp_path / "events.db", tmp_path / "in-flight"
    code = textwrap.dedent("""
        import sys
        import time
        from pathlib import Path
        from src.alerts.generator import make_alert
        from src.contracts import Event
        from src.outbox import EventJournal, DurableSink

        journal = EventJournal(sys.argv[1])
        event = Event(id="crash-event", t_start=1, t_confirmed=2, confidence=.9)
        journal.record([(event, make_alert(event))], ("storage", "bus"))
        def handler(event, alert):
            Path(sys.argv[2]).write_text(event.id)
            time.sleep(60)
        sink = DurableSink(journal, "storage", handler)
        time.sleep(60)
    """)
    process = subprocess.Popen([sys.executable, "-c", code, str(path), str(marker)])
    try:
        wait_until(lambda: marker.exists() or process.poll() is not None, timeout=15)
        assert marker.exists() and marker.read_text() == "crash-event"
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)

    journal = EventJournal(path)
    assert journal.get("crash-event")["id"] == "crash-event"
    assert journal.stats("storage")["queue_depth"] == 1
    assert journal.stats("bus")["queue_depth"] == 1
    store = Store("sqlite:///:memory:")
    delivered = []
    first = DurableSink(journal, "storage", store.add)
    second = DurableSink(journal, "bus", lambda ev, alert: delivered.append(alert.event_id))
    try:
        wait_until(lambda: journal.stats("storage")["delivered"] == journal.stats("bus")["delivered"] == 1)
        assert store.get("crash-event")["id"] == "crash-event"
        assert delivered == ["crash-event"]
    finally:
        assert first.close()
        assert second.close()
        journal.close()
    reopened = EventJournal(path)
    assert reopened.next_job("storage") is None
    assert reopened.next_job("bus") is None
    assert reopened.recent_alerts(1)[0].event_id == "crash-event"
    reopened.close()


def test_retry_and_independent_delivery(tmp_path):
    journal = EventJournal(tmp_path / "events.db")
    calls = []

    def flaky(event, alert):
        calls.append(event.id)
        if len(calls) == 1:
            raise OSError("external DB down")

    journal.record([pair()], ("storage", "bus"))
    first = DurableSink(journal, "storage", flaky)
    second = DurableSink(journal, "bus", lambda *args: None)
    try:
        wait_until(lambda: journal.stats("bus")["delivered"] == 1)
        wait_until(lambda: journal.stats("storage")["failed"] == 1)
        wait_until(lambda: journal.stats("storage")["delivered"] == 1)
        assert calls == ["test-event", "test-event"]
    finally:
        assert first.close()
        assert second.close()
        journal.close()


def test_store_is_idempotent_on_duplicate():
    store = Store("sqlite:///:memory:")
    event, alert = pair()
    store.add(event, alert)
    store.add(event, alert)
    assert len(store.list()) == 1
    other = event.model_copy(update={"confidence": 0.8})
    with pytest.raises(ValueError, match="collision"):
        store.add(other, make_alert(other))
    assert store.get(event.id)["confidence"] == 0.9


def test_pipeline_persists_before_acceptance_and_restores_api(tmp_path):
    path = tmp_path / "events.db"
    journal = EventJournal(path)
    pipe = Pipeline(bus=InMemoryBus(), async_delivery=True, journal=journal)
    for obs in demo_scene(t0=1_800_000_000).frames(14):
        for alert in pipe.on_observation(obs):
            assert journal.get(alert.event_id) is not None
    event_id = pipe.recent_alerts()[0].event_id
    assert pipe.close()

    reopened = EventJournal(path)
    restored = Pipeline(bus=InMemoryBus(), async_delivery=True, journal=reopened)
    ctx = Context(restored)
    try:
        with TestClient(create_app(ctx)) as client:
            assert client.get("/api/events").json()[0]["id"] == event_id
            assert client.get(f"/api/events/{event_id}").status_code == 200
            assert "chronopose_journal_healthy 1" in client.get("/metrics").text
        assert restored.recent_alerts()[0].event_id == event_id
    finally:
        assert restored.close()


def test_failed_disk_commit_never_reports_acceptance(tmp_path, monkeypatch):
    journal = EventJournal(tmp_path / "events.db")
    bus = InMemoryBus()
    pipe = Pipeline(bus=bus, async_delivery=True, journal=journal)

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(journal, "record", fail)
    with pytest.raises(OSError, match="disk full"):
        for obs in demo_scene(t0=1_800_000_000).frames(14):
            pipe.on_observation(obs)
    assert not pipe.recent_alerts()
    assert pipe.journal_status()["status"] == "unavailable"
    assert not [item for item in bus.published if item[0] == "cps/alerts"]
    with pytest.raises(RuntimeError, match="restart"):
        pipe.on_observation(demo_scene().observation(0, 0))
    assert pipe.close()


def test_mqtt_requires_broker_confirmation():
    bus = MqttBus.__new__(MqttBus)
    bus._lock = threading.Lock()
    bus.publish_errors = 0
    confirmed = [False]
    info = SimpleNamespace(rc=0, wait_for_publish=lambda **kwargs: None, is_published=lambda: confirmed[0])
    bus.client = SimpleNamespace(is_connected=lambda: True, publish=lambda *args, **kwargs: info)
    with pytest.raises(TimeoutError, match="PUBACK"):
        bus.publish_confirmed("cps/alerts", {})
    assert bus.publish_errors == 1
    confirmed[0] = True
    bus.publish_confirmed("cps/alerts", {})
