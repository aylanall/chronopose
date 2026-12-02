# chronopose

Студенческий НИП: детекция ключевых точек и классификация поведения человека в киберфизической системе.
Видим позу → понимаем действие → оповещаем словами.

- **Цель ближайшая:** MVP к 1 декабря 2026 — см. [docs/mvp.md](docs/mvp.md).
- **Задачи:** Jira, проект SCRUM на chronopose.atlassian.net. Публичная копия доски — [chronopose.github.io/chronopose/board](https://chronopose.github.io/chronopose/board/) (снимок, файлы в `docs/board/`).
- **Презентация:** [chronopose.github.io/chronopose/slides](https://chronopose.github.io/chronopose/slides/) — светлая и неоновая версии, исходники в `docs/slides/`.
- **Роли:** [ROLES.md](ROLES.md) — заполняется автоматически.
- **Железо:** только то, что есть — Android-смартфоны и одна ESP32.
- **Как работаем:** [docs/process.md](docs/process.md) — PR, ревью, гейт качества, релизы. Цели — [docs/okr.md](docs/okr.md), решения — [docs/adr/](docs/adr/).

## Быстрый старт

```bash
pip install -r requirements-dev.txt
python -m src.app --synthetic          # пульт на http://localhost:8000, железо не нужно
```

Реальная система с телефонами и ESP32 — [docs/run.md](docs/run.md).
Диагностика, readiness, метрики и лимиты — [docs/observability.md](docs/observability.md).

## Как работать в команде

Все пять ролей закреплены. Актуальный состав и зоны ответственности — в [ROLES.md](ROLES.md). Если инженерная роль освободится, её получает тот, кто первым закроет задачу этой роли.

1. Возьмите задачу в Jira или на [публичной доске](https://chronopose.github.io/chronopose/board/) (метки `role-cv`, `role-ml`, `role-iot`, `role-web`, `role-dm` подсказывают роль).
2. Примите приглашение в общий репозиторий и работайте в отдельной ветке, например `feat/SCRUM-31-pose`.
3. В последнем коммите задачи добавьте строку:

   ```
   SCRUM-31: обёртка над YOLO-pose

   Task-Done: SCRUM-31
   ```

4. Откройте Pull Request в `main`. После ревью и успешного CI руководитель принимает изменения. Workflow `claim-role` учтёт закрытую задачу и закрепит за вами роль, если она свободна.

Задачи других ролей брать можно — это засчитывается как помощь.
Важно: GitHub должен узнавать автора коммита — укажите в `git config user.email` почту из своего аккаунта GitHub.

## Структура

```
src/          код системы (events, alerts, iot, replay)
firmware/     скетч ESP32
training/     вход в контур обучения, признаки, модели и эксперименты
site/         вход в контур сайта, демо-панель и публикация Pages
eval/         записи для прогона и база метрик
scripts/      роли, гейт качества, метрики команды
docs/         MVP, процесс, OKR, ADR, шаблоны (дизайн, статус, постмортем, карточка модели)
tests/        pytest
.github/      CI и захват ролей
```

## Вклад в проект

- [LugBurz23](https://github.com/LugBurz23) — приём телеметрии IMU по MQTT и настройка авторизации Mosquitto. [PR №17](https://github.com/chronopose/chronopose/pull/17), [PR №18](https://github.com/chronopose/chronopose/pull/18).

## Локально

```bash
pip install -r requirements-dev.txt
pre-commit install               # проверки перед каждым коммитом
ruff check .
pytest -q
python scripts/eval_gate.py      # качество на записях: полнота, ложные тревоги, задержка
python -m src.replay eval/recordings/fall_with_imu.jsonl   # прогон «падение → оповещение» без железа
```
