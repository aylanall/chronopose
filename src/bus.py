"""Шина сообщений: MQTT в системе, память — в тестах и демо без брокера.

Схема топиков — docs/mqtt.md. Подписка поддерживает шаблоны MQTT: + (один уровень) и # (хвост).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections import deque
from typing import Callable, Deque, Dict, List, Tuple

Handler = Callable[[str, dict], None]
log = logging.getLogger(__name__)


def topic_matches(pattern: str, topic: str) -> bool:
    p, t = pattern.split("/"), topic.split("/")
    for i, part in enumerate(p):
        if part == "#":
            return True
        if i >= len(t) or (part != "+" and part != t[i]):
            return False
    return len(p) == len(t)


class InMemoryBus:
    """Синхронная шина в памяти: publish сразу вызывает подписчиков."""

    def __init__(self) -> None:
        self._subs: List[Tuple[str, Handler]] = []
        self._lock = threading.Lock()
        self.published: Deque[Tuple[str, dict]] = deque(maxlen=2048)
        self.handler_errors = 0

    def subscribe(self, pattern: str, handler: Handler) -> None:
        with self._lock:
            self._subs.append((pattern, handler))

    def publish(self, topic: str, payload: dict, retain: bool = False) -> None:
        with self._lock:
            self.published.append((topic, payload))
            subs = list(self._subs)
        for pattern, handler in subs:
            if topic_matches(pattern, topic):
                try:
                    handler(topic, payload)
                except Exception:
                    with self._lock:
                        self.handler_errors += 1
                    log.exception("in-memory message handler failed")

    def health(self) -> dict:
        with self._lock:
            return {"mode": "memory", "connected": True, "handler_errors": self.handler_errors}

    def publish_confirmed(self, topic: str, payload: dict) -> None:
        self.publish(topic, payload)

    def close(self) -> None:
        pass


class MqttBus:
    """paho-mqtt (Callback API v2). Логин и пароль — из MQTT_USER / MQTT_PASSWORD."""

    def __init__(self, host: str = "localhost", port: int = 1883, client_id: str = "chronopose") -> None:
        import paho.mqtt.client as mqtt

        self._handlers: Dict[str, List[Handler]] = {}
        self._lock = threading.Lock()
        self.handler_errors = 0
        self.publish_errors = 0
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        user = os.environ.get("MQTT_USER")
        if user:
            self.client.username_pw_set(user, os.environ.get("MQTT_PASSWORD"))
        self.client.max_queued_messages_set(256)
        self.client.max_inflight_messages_set(20)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(min_delay=1, max_delay=10)
        self.client.connect_async(host, port, keepalive=30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code.is_failure:
            return
        with self._lock:
            patterns = list(self._handlers)
        for pattern in patterns:  # после переподключения подписки восстанавливаются
            client.subscribe(pattern, qos=1)

    def _on_message(self, client, userdata, msg) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = {"raw": msg.payload.decode("utf-8", "replace")}
        if not isinstance(payload, dict):
            payload = {"raw": payload}
        with self._lock:
            subscriptions = [(p, tuple(h)) for p, h in self._handlers.items()]
        for pattern, handlers in subscriptions:
            if topic_matches(pattern, msg.topic):
                for h in handlers:
                    try:
                        h(msg.topic, payload)
                    except Exception:
                        with self._lock:
                            self.handler_errors += 1
                        log.exception("MQTT message handler failed")

    def subscribe(self, pattern: str, handler: Handler) -> None:
        with self._lock:
            self._handlers.setdefault(pattern, []).append(handler)
        self.client.subscribe(pattern, qos=1)

    def publish(self, topic: str, payload: dict, retain: bool = False) -> None:
        qos = 1 if topic.startswith("cps/alerts") or topic.endswith("/status") else 0
        info = self.client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=qos, retain=retain)
        if info.rc != 0:
            with self._lock:
                self.publish_errors += 1
            if topic.startswith("cps/alerts"):
                raise RuntimeError(f"MQTT alert publish not accepted: rc={info.rc}")
            # Потеря телеметрии не должна останавливать её источник.
            log.debug("MQTT telemetry publish not accepted: rc=%s", info.rc)

    def health(self) -> dict:
        with self._lock:
            return {"mode": "mqtt", "connected": self.client.is_connected(),
                    "handler_errors": self.handler_errors, "publish_errors": self.publish_errors}

    def publish_confirmed(self, topic: str, payload: dict, timeout: float = 5) -> None:
        """QoS 1: успех означает PUBACK брокера, не подтверждение ESP32."""
        try:
            if not self.client.is_connected():
                raise RuntimeError("MQTT disconnected")
            info = self.client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=1)
            if info.rc != 0:
                raise RuntimeError(f"MQTT publish rejected: rc={info.rc}")
            info.wait_for_publish(timeout=timeout)
            if not info.is_published():
                raise TimeoutError("MQTT PUBACK timeout")
        except Exception:
            with self._lock:
                self.publish_errors += 1
            raise

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()
