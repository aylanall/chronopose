#!/usr/bin/env python3
"""
Симулятор ESP32 (SCRUM-85).
Подписывается на MQTT-топик алертов, выводит сообщение и подает звуковой сигнал.
"""

import sys
import time

import paho.mqtt.client as mqtt

# Настройки (должны совпадать с mosquitto.conf)
BROKER = "localhost"
PORT = 1883
USER = "esp32"
PASSWORD = "secret_esp32"
TOPIC_ALERTS = "cps/alerts"

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print(f"✅ [ESP32-СИМ] Подключён к брокеру {BROKER}:{PORT}")
        client.subscribe(TOPIC_ALERTS)
        print(f"👂 [ESP32-СИМ] Ожидание сигналов тревоги в топике '{TOPIC_ALERTS}'...\n")
    else:
        print(f"❌ [ESP32-СИМ] Ошибка подключения, код {rc}")

def on_message(client, userdata, msg):
    payload = msg.payload.decode("utf-8", errors="replace")
    
    # Имитация пищалки (символ \a издает звук в терминале)
    print("\a", end="") 
    print(f"🚨 [ESP32-СИМ] ТРЕВОГА! Получено сообщение: {payload}")
    print("🔊 [ESP32-СИМ] ПИЩАЛКА: пип-пип-пип!")
    print(f"⏱️  Время: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

def main():
    client = mqtt.Client()
    client.username_pw_set(USER, PASSWORD)
    client.on_connect = on_connect
    client.on_message = on_message

    try:
        client.connect(BROKER, PORT, 60)
        client.loop_forever()
    except ConnectionRefusedError:
        print(f"❌ Не удалось подключиться к {BROKER}:{PORT}. Запущен ли Mosquitto?")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[ESP32-СИМ] Остановлено пользователем.")
        client.disconnect()

if __name__ == "__main__":
    main()
