"""Изолированная доставка событий: ограниченная очередь на каждого потребителя."""
from __future__ import annotations

import logging
import threading
import time
from queue import Empty, Full, Queue

log = logging.getLogger(__name__)


class DeliverySink:
    """Синхронный режим для replay/тестов; рабочий режим — отдельный поток.

    Переполнение отклоняет новые задания явно. Гарантия доставки после
    перезапуска требует durable outbox, которого здесь пока нет.
    """

    def __init__(self, name, handler, *, threaded=False, capacity=256):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.name, self.handler = name, handler
        self.queue = Queue(maxsize=capacity)
        self.threaded = threaded
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._active_since = None
        self._accepted = self._delivered = self._failed = self._rejected = 0
        self._last_failed = False
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name=f"delivery-{name}", daemon=True)
            self._thread.start()

    def submit(self, event, alert):
        with self._lock:
            if self._closed.is_set():
                self._rejected += 1
                self._last_failed = True
                return False
            if self.threaded:
                try:
                    self.queue.put_nowait((event, alert))
                except Full:
                    self._rejected += 1
                    self._last_failed = True
                    log.error("delivery queue full: sink=%s event_id=%s", self.name, alert.event_id)
                    return False
            self._accepted += 1
        if not self.threaded:
            self._deliver(event, alert)
        return True

    def _deliver(self, event, alert):
        with self._lock:
            self._active_since = time.monotonic()
        try:
            self.handler(event, alert)
        except Exception:
            log.exception("delivery failed: sink=%s event_id=%s", self.name, alert.event_id)
            with self._lock:
                self._failed += 1
                self._last_failed = True
        else:
            with self._lock:
                self._delivered += 1
                self._last_failed = False
        finally:
            with self._lock:
                self._active_since = None

    def _run(self):
        while not self._closed.is_set() or not self.queue.empty():
            try:
                event, alert = self.queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                self._deliver(event, alert)
            finally:
                self.queue.task_done()

    def snapshot(self):
        with self._lock:
            stalled = self._active_since is not None and time.monotonic() - self._active_since > 5
            return {
                "accepted": self._accepted,
                "delivered": self._delivered,
                "failed": self._failed,
                "rejected": self._rejected,
                "queue_depth": self.queue.qsize(),
                "capacity": self.queue.maxsize,
                "status": "degraded" if stalled or self._last_failed or self.queue.full() else "healthy",
            }

    def close(self, timeout=1.0):
        with self._lock:
            self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                log.error("delivery did not drain before shutdown: sink=%s", self.name)
                return False
        return True
