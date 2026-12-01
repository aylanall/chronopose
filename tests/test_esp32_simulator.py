from scripts.iot import esp32_alarm_simulator


def test_simulator_has_main():
    """Проверяем, что у симулятора есть точка входа"""
    assert hasattr(esp32_alarm_simulator, "main")
