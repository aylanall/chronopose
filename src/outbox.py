"""Дисковый журнал и независимые повторные доставки (один процесс приложения)."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

from src.contracts import Alert, Event
from src.disk_probe import DiskProbe
from src.telemetry import measured, operation, trace_parent

log = logging.getLogger(__name__)


class EventJournal:
    """Событие принято только после COMMIT записи и всех заданий доставки."""

    def __init__(self, path):
        if str(path) in ("", ":memory:"):
            raise ValueError("durable journal requires a file")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._healthy = True
        self._stats = {}
        self.conn = sqlite3.connect(path, timeout=2, isolation_level=None, check_same_thread=False)
        if self.conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            self.conn.close()
            raise RuntimeError("event journal requires SQLite WAL support")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS journal_events (
                id TEXT PRIMARY KEY, confirmed REAL NOT NULL, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS journal_delivery (
                event_id TEXT NOT NULL REFERENCES journal_events(id),
                sink TEXT NOT NULL, created REAL NOT NULL, due REAL NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, delivered INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (event_id, sink)
            );
            CREATE INDEX IF NOT EXISTS delivery_due
                ON journal_delivery(sink, delivered, due);
            CREATE INDEX IF NOT EXISTS journal_confirmed ON journal_events(confirmed);
            CREATE TABLE IF NOT EXISTS journal_trace (
                event_id TEXT PRIMARY KEY REFERENCES journal_events(id),
                traceparent TEXT NOT NULL
            );
        """)
        self._refresh()
        self.disk_probe = DiskProbe(path.parent, os.environ.get("EVENT_BACKUP_DIRECTORY"))

    def _refresh(self):
        rows = self.conn.execute("""
            SELECT sink, COUNT(*), SUM(delivered), SUM(attempts),
                   MIN(CASE WHEN delivered = 0 THEN created END)
            FROM journal_delivery GROUP BY sink
        """).fetchall()
        with self._stats_lock:
            self._stats = {sink: (count, delivered, failed, oldest)
                           for sink, count, delivered, failed, oldest in rows}
            self._healthy = True

    def _error(self):
        with self._stats_lock:
            self._healthy = False

    def health(self):
        with self._stats_lock:
            status = "healthy" if self._healthy else "unavailable"
        return {"status": status, "disk": self.disk_probe.snapshot()}

    def stats(self, sink):
        with self._stats_lock:
            accepted, delivered, failed, oldest = self._stats.get(sink, (0, 0, 0, None))
            healthy = self._healthy
        age = max(0, time.time() - oldest) if oldest is not None else 0
        return {"accepted": accepted, "delivered": delivered, "failed": failed,
                "rejected": 0, "queue_depth": accepted - delivered, "capacity": 0,
                "oldest_pending_s": age,
                "status": "healthy" if healthy and age <= 5 else "degraded"}

    @measured("journal.commit")
    def record(self, pairs, sinks):
        now = time.time()
        with self._lock:
            try:
                self.conn.execute("BEGIN IMMEDIATE")
                for event, alert in pairs:
                    if event.id != alert.event_id:
                        raise ValueError("event ID mismatch")
                    payload = json.dumps({"event": event.model_dump(), "alert": alert.model_dump()},
                                         ensure_ascii=False, sort_keys=True, allow_nan=False)
                    self.conn.execute(
                        "INSERT INTO journal_events VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING",
                        (event.id, event.t_confirmed, payload),
                    )
                    existing = self.conn.execute(
                        "SELECT payload FROM journal_events WHERE id=?", (event.id,)
                    ).fetchone()
                    if existing[0] != payload:
                        raise ValueError("event ID collision")
                    parent = trace_parent()
                    if parent:
                        self.conn.execute(
                            "INSERT INTO journal_trace VALUES (?, ?) ON CONFLICT(event_id) DO NOTHING",
                            (event.id, parent),
                        )
                    for sink in sinks:
                        self.conn.execute("""
                            INSERT INTO journal_delivery(event_id,sink,created,due)
                            VALUES (?,?,?,?) ON CONFLICT(event_id,sink) DO NOTHING
                        """, (event.id, sink, now, now))
                self.conn.execute("COMMIT")
            except Exception:
                self._error()
                if self.conn.in_transaction:
                    self.conn.execute("ROLLBACK")
                raise
            # Статистика не входит в критерий успешного COMMIT.
            try:
                self._refresh()
            except sqlite3.Error:
                self._error()
                log.exception("journal statistics unavailable")

    def next_job(self, sink):
        with self._lock:
            try:
                row = self.conn.execute("""
                    SELECT j.payload, d.attempts FROM journal_delivery d
                    JOIN journal_events j ON j.id=d.event_id
                    WHERE d.sink=? AND d.delivered=0 AND d.due<=?
                    ORDER BY d.due, d.created, d.event_id LIMIT 1
                """, (sink, time.time())).fetchone()
            except sqlite3.Error:
                self._error()
                raise
        if row is None:
            return None
        payload = json.loads(row[0])
        return Event.model_validate(payload["event"]), Alert.model_validate(payload["alert"]), row[1]

    def trace_for(self, event_id):
        with self._lock:
            row = self.conn.execute(
                "SELECT traceparent FROM journal_trace WHERE event_id=?", (event_id,)
            ).fetchone()
        return row[0] if row else None

    def finish(self, sink, event_id, attempts, *, success):
        with self._lock:
            try:
                if success:
                    self.conn.execute(
                        "UPDATE journal_delivery SET delivered=1 WHERE sink=? AND event_id=?",
                        (sink, event_id),
                    )
                else:
                    due = time.time() + min(60, 2 ** min(attempts, 6))
                    self.conn.execute("""
                        UPDATE journal_delivery SET attempts=attempts+1,due=?
                        WHERE sink=? AND event_id=? AND delivered=0
                    """, (due, sink, event_id))
                self._refresh()
            except sqlite3.Error:
                self._error()
                raise

    def _payloads(self, sql, args):
        with self._lock:
            return [json.loads(r[0]) for r in self.conn.execute(sql, args).fetchall()]

    def recent_alerts(self, limit):
        rows = self._payloads(
            "SELECT payload FROM journal_events ORDER BY confirmed DESC,id DESC LIMIT ?", (limit,)
        )
        return [Alert.model_validate(p["alert"]) for p in reversed(rows)]

    @staticmethod
    def _row(payload):
        return {**payload["event"], "text": payload["alert"]["text"]}

    def list(self, limit):
        return [self._row(p) for p in self._payloads(
            "SELECT payload FROM journal_events ORDER BY confirmed DESC,id DESC LIMIT ?", (limit,)
        )]

    def get(self, event_id):
        rows = self._payloads("SELECT payload FROM journal_events WHERE id=?", (event_id,))
        return self._row(rows[0]) if rows else None

    def close(self):
        self.disk_probe.close()
        with self._lock:
            self.conn.close()


class DurableSink:
    """Повторная доставка at-least-once; внешние вызовы не держат SQLite lock."""

    def __init__(self, journal, name, handler):
        self.journal, self.name, self.handler = journal, name, handler
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"outbox-{name}", daemon=True)
        self._thread.start()

    def wake(self):
        self._wake.set()

    def _run(self):
        while not self._stop.is_set():
            try:
                job = self.journal.next_job(self.name)
                if job is not None:
                    event, alert, attempts = job
                    try:
                        if self.name in ("storage", "bus"):
                            with operation("outbox." + self.name, self.journal.trace_for(event.id)) as span:
                                span.set_attribute("event.id", event.id)
                                span.set_attribute("delivery.attempt", attempts + 1)
                                self.handler(event, alert)
                                log.info("delivery completed: sink=%s event_id=%s", self.name, event.id)
                        else:
                            self.handler(event, alert)
                    except Exception:
                        log.warning("retry delivery: sink=%s event_id=%s", self.name, event.id)
                        self.journal.finish(self.name, event.id, attempts, success=False)
                    else:
                        self.journal.finish(self.name, event.id, attempts, success=True)
                    continue
            except Exception:
                log.exception("outbox worker error: sink=%s", self.name)
            self._wake.wait(0.25)
            self._wake.clear()

    def snapshot(self):
        return self.journal.stats(self.name)

    def close(self, timeout=1.0):
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()
