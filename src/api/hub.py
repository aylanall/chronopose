"""Ограниченный ingress и независимые очереди WebSocket-клиентов."""
from __future__ import annotations

import asyncio
import threading
from collections import deque


class Hub:
    def __init__(self, ingress_capacity=256, client_capacity=64, max_clients=32):
        if min(ingress_capacity, client_capacity, max_clients) < 1:
            raise ValueError("capacities must be positive")
        self.ingress_capacity = ingress_capacity
        self.client_capacity = client_capacity
        self.max_clients = max_clients
        self.queues = set()
        self._overflowed = set()
        self._pending = deque()
        self._lock = threading.Lock()
        self.loop = None
        self._scheduled = self._overflow = False
        self._ingress_rejected = self._slow_clients = self._send_timeouts = 0

    def bind(self, loop):
        with self._lock:
            if self.loop is not loop:
                self._pending.clear()
                self._scheduled = self._overflow = False
                self.loop = loop

    def unbind(self):
        with self._lock:
            self.loop = None
            self._pending.clear()
            self._scheduled = self._overflow = False

    def subscribe(self):
        with self._lock:
            if len(self.queues) >= self.max_clients:
                return None
            q = asyncio.Queue(maxsize=self.client_capacity)
            self.queues.add(q)
            return q

    def discard(self, q):
        with self._lock:
            self.queues.discard(q)
            self._overflowed.discard(q)

    def publish(self, message):
        # Один запланированный callback вместо неограниченного call_soon_threadsafe на каждую тревогу.
        with self._lock:
            loop = self.loop
            if loop is None or not self.queues:
                return
            if len(self._pending) >= self.ingress_capacity:
                self._ingress_rejected += 1
                self._overflow = True
            else:
                self._pending.append(message)
            if not self._scheduled:
                self._scheduled = True
                try:
                    loop.call_soon_threadsafe(self._drain, loop)
                except RuntimeError:
                    self._pending.clear()
                    self._scheduled = self._overflow = False

    def _disconnect_slow(self, q):
        if q in self._overflowed:
            return
        self._overflowed.add(q)
        self._slow_clients += 1
        while not q.empty():
            q.get_nowait()
            q.task_done()
        q.put_nowait(None)  # явный сигнал разрыва; клиент перечитывает журнал

    def _drain(self, loop):
        # Только event loop читает и меняет очереди asyncio.
        with self._lock:
            if self.loop is not loop:
                return
            messages = tuple(self._pending)
            self._pending.clear()
            self._scheduled = False
            overflow, self._overflow = self._overflow, False
            for q in self.queues:
                if overflow:
                    self._disconnect_slow(q)
                    continue
                if q in self._overflowed:
                    continue
                for message in messages:
                    if q.full():
                        self._disconnect_slow(q)
                        break
                    q.put_nowait(message)

    def record_timeout(self):
        with self._lock:
            self._send_timeouts += 1

    def snapshot(self):
        with self._lock:
            return {"clients": len(self.queues), "max_clients": self.max_clients,
                    "pending": len(self._pending), "ingress_capacity": self.ingress_capacity,
                    "client_capacity": self.client_capacity, "ingress_rejected": self._ingress_rejected,
                    "slow_clients_disconnected": self._slow_clients, "send_timeouts": self._send_timeouts}
