"""Tests for bounded telemetry and correlation across persisted events."""
import json
import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src import telemetry
from src.alerts.generator import make_alert
from src.api.app import Context, create_app
from src.contracts import Event
from src.logging_config import JsonFormatter
from src.outbox import EventJournal
from src.pipeline import Pipeline


@pytest.fixture
def exporter(monkeypatch):
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(telemetry, "_provider", provider)
    yield memory
    provider.shutdown()


def test_json_logging_redacts_and_correlates(exporter):
    with telemetry.operation("observation"):
        record = logging.LogRecord("test", logging.WARNING, __file__, 1,
                                   "event_id=evt-1 url=http://u:p@host password=secret", (), None)
        data = json.loads(JsonFormatter().format(record))
    assert data["level"] == "WARNING"
    assert data["event_id"] == "evt-1"
    assert "secret" not in data["message"]
    assert "u:p" not in data["message"]
    span = exporter.get_finished_spans()[0]
    assert data["trace_id"] == f"{span.context.trace_id:032x}"


def test_trace_context_survives_reopen(tmp_path, exporter):
    path = tmp_path / "events.db"
    journal = EventJournal(path)
    event = Event(id="evt-1", t_start=1, t_confirmed=2, confidence=0.9)
    with telemetry.operation("observation"):
        journal.record([(event, make_alert(event))], ("storage",))
    journal.close()
    reopened = EventJournal(path)
    parent = reopened.trace_for(event.id)
    assert parent
    with telemetry.operation("outbox.storage", parent):
        pass
    reopened.close()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["outbox.storage"].context.trace_id == spans["journal.commit"].context.trace_id
    assert spans["outbox.storage"].parent.span_id == spans["journal.commit"].context.span_id


def test_latency_histogram_and_exception(exporter):
    with pytest.raises(RuntimeError):
        with telemetry.operation("classifier"):
            raise RuntimeError("private secret")
    span = exporter.get_finished_spans()[-1]
    assert span.status.status_code.name == "ERROR"
    assert not span.events  # exception payload intentionally not exported
    output = telemetry.performance_metrics()
    assert 'chronopose_operation_duration_seconds_bucket{operation="classifier",le="+Inf"}' in output
    assert 'chronopose_operation_errors_total{operation="classifier"}' in output
    assert "private secret" not in output
    with pytest.raises(ValueError):
        with telemetry.operation("unbounded-label"):
            pass


def test_http_trace_uses_route_template(exporter):
    ctx = Context(Pipeline())
    ctx.cameras["cam"] = SimpleNamespace(connected=False, last_frame_at=None)
    with TestClient(create_app(ctx)) as client:
        assert client.get("/api/events/private-id").status_code == 404
        assert client.get("/health/ready").status_code == 503
        metrics = client.get("/metrics")
        assert "chronopose_operation_duration_seconds_count" in metrics.text
        assert 'chronopose_http_responses_total{status_class="5xx"}' in metrics.text
    spans = [s for s in exporter.get_finished_spans() if s.name == "http.request"]
    assert any(s.attributes["http.route"] == "/api/events/{event_id}" for s in spans)
    assert any(s.status.status_code.name == "ERROR" for s in spans)
    assert all("private-id" not in str(s.attributes) for s in spans)
    assert ctx.pipeline.close()
