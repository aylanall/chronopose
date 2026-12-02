"""Bounded performance metrics and opt-in OTLP tracing."""
from __future__ import annotations

import functools
import os
import threading
import time
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

OPERATIONS = ("observation", "classifier", "fusion", "journal.commit", "outbox.storage", "outbox.bus", "http.request")
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
_lock = threading.Lock()
_stats = {name: [0, 0, 0.0, [0] * len(BUCKETS)] for name in OPERATIONS}
_http = {name: 0 for name in ("1xx", "2xx", "3xx", "4xx", "5xx", "other")}
_provider = None
_propagator = TraceContextTextMapPropagator()


def configure_tracing():
    """Only enable exporting when explicitly configured; bounded asynchronous queue."""
    global _provider
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint or _provider is not None:
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    ratio = float(os.environ.get("CHRONOPOSE_TRACE_SAMPLE_RATIO", "0.1"))
    if not 0 <= ratio <= 1:
        raise ValueError("trace sample ratio must be within [0,1]")
    provider = TracerProvider(resource=Resource.create({"service.name": "chronopose"}),
                              sampler=ParentBased(TraceIdRatioBased(ratio)))
    provider.add_span_processor(BatchSpanProcessor(
        OTLPSpanExporter(endpoint=endpoint, timeout=3),
        max_queue_size=512, max_export_batch_size=128, schedule_delay_millis=1000,
    ))
    _provider = provider


def shutdown_tracing():
    global _provider
    if _provider is not None:
        provider, _provider = _provider, None
        provider.shutdown()


def trace_parent():
    carrier = {}
    _propagator.inject(carrier)
    return carrier.get("traceparent")


@contextmanager
def operation(name, parent=None):
    if name not in _stats:
        raise ValueError("unknown telemetry operation")
    context = _propagator.extract({"traceparent": parent}) if parent else None
    tracer = _provider.get_tracer("chronopose") if _provider else trace.NoOpTracer()
    start = time.monotonic()
    failed = False
    try:
        with tracer.start_as_current_span(name, context=context, record_exception=False,
                                          set_status_on_exception=False) as span:
            try:
                yield span
            except Exception:
                failed = True
                span.set_status(Status(StatusCode.ERROR))
                raise
    finally:
        elapsed = time.monotonic() - start
        with _lock:
            stat = _stats[name]
            stat[0] += 1
            stat[1] += int(failed)
            stat[2] += elapsed
            for i, boundary in enumerate(BUCKETS):
                stat[3][i] += int(elapsed <= boundary)


def measured(name):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with operation(name):
                return fn(*args, **kwargs)
        return wrapper
    return decorate


def record_http_status(status):
    family = f"{status // 100}xx"
    with _lock:
        _http[family if family in _http else "other"] += 1


def performance_metrics():
    with _lock:
        rows = [(n, a, b, c, tuple(d)) for n, (a, b, c, d) in _stats.items()]
        responses = tuple(_http.items())
    prefix = "chronopose_operation_duration_seconds"
    lines = [f"# HELP {prefix} Operation latency in seconds", f"# TYPE {prefix} histogram",
             "# HELP chronopose_operation_errors_total Operation failures",
             "# TYPE chronopose_operation_errors_total counter"]
    for name, count, errors, duration, buckets in rows:
        for boundary, value in zip(BUCKETS, buckets):
            lines.append(f'{prefix}_bucket{{operation="{name}",le="{boundary}"}} {value}')
        lines.extend([
            f'{prefix}_bucket{{operation="{name}",le="+Inf"}} {count}',
            f'{prefix}_count{{operation="{name}"}} {count}',
            f'{prefix}_sum{{operation="{name}"}} {duration}',
            f'chronopose_operation_errors_total{{operation="{name}"}} {errors}',
        ])
    lines.extend(["# HELP chronopose_http_responses_total HTTP responses by status class",
                  "# TYPE chronopose_http_responses_total counter"])
    lines.extend(f'chronopose_http_responses_total{{status_class="{family}"}} {count}'
                 for family, count in responses)
    return "\n".join(lines) + "\n"
