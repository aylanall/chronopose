# Зрение ChronoPose

## Запуск на Windows

Установите зависимости из `requirements-vision.txt` в Python 3.11. Для Windows с DirectML отдельный каталог провайдера позволяет сохранить основное окружение PyTorch. Команды выполняются из корня проекта. Модели, открытые кадры и отчёты прогонов находятся в игнорируемых каталогах.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-vision.txt
.\.venv\Scripts\python -m pip install onnx onnxscript
.\.venv\Scripts\python -m pip install --no-deps --target data/dml-backend onnxruntime-directml==1.24.4
$env:YOLO_CONFIG_DIR = 'data/ultralytics'
.\.venv\Scripts\python -m scripts.fetch_wildtrack
.\.venv\Scripts\python -c "from ultralytics import YOLO; YOLO('models/yolo26n-pose.pt').export(format='onnx', imgsz=640, opset=17, simplify=False)"
$env:PYTHONPATH = (Resolve-Path data/dml-backend).Path
.\.venv\Scripts\python -m scripts.check_camera_runtime --model models/yolo26n-pose.onnx --device dml:1 --output data/two-cameras-gpu.json
```

Для последней команды скачайте OSNet по ссылке ниже в `data/osnet_x0_25_msmt17.onnx`. На проверенном ноутбуке DXGI-адаптер 1 — RTX 2050. На другой Windows-машине определите индекс командой ниже после установки `rtmlib`. Для PyTorch с CUDA используйте `--model models/yolo26n-pose.pt --vision-device 0`.

```powershell
.\.venv\Scripts\python -c "from scripts.bench_directml import adapters; print(adapters())"
.\.venv\Scripts\python -m src.app --camera http://PHONE1:8080/video --extra-camera cam_02=http://PHONE2:8080/video --vision-device dml:1 --model models/yolo26n-pose.onnx --host 127.0.0.1
```

Откройте `/api/cameras`, `/api/people` и `/api/cameras/cam_02/snapshot.jpg` на порте 8000. Добавьте `--reid-weights data/osnet_x0_25_msmt17.onnx --topology config/topology.yaml` для экспериментального межкамерного номера. Скорректируйте направления и интервалы перехода под помещение. Привязка телефона-IMU остаётся у первой камеры. Для перехода, где мало наблюдений или совпадают две кандидатуры, интерфейс показывает `?`.

## SCRUM-32. Поза и перекрытие

200 публичных кадров WILDTRACK v1, камеры C1 и C2, номера 0–495 с шагом 5. Из каждого кадра берём одну размеченную область человека по воспроизводимому правилу. Все модели получают одну и ту же область 160×256. Качество локализации людей в полном кадре оценивается отдельно. [Набор EPFL](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/), [зеркало Kaggle](https://www.kaggle.com/datasets/aryashah2k/large-scale-multicamera-detection-dataset)

| Модель | Медиана на CPU, мс | P95, мс | Пропущено областей из 200 | Дрожание, медиана в пикселях | Потеря суставов под маской |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26n-pose | 42,95 | 121,81 | 12 | 1,75 | 583 / 2581 (22,6%) |
| RTMPose-s | 11,70 | 14,60 | 3 | 1,63 | 291 / 3060 (9,5%) |
| OpenPifPaf ShuffleNetV2k16 | 149,57 | 353,01 | 21 | 0,83 | 532 / 2082 (25,6%) |

Дрожание — остаточное смещение сустава после сдвига изображения на 4 пикселя и компенсации сдвига. Учитываются точки с уверенностью ≥0,3 на обоих изображениях. Для перекрытия закрашивается прямоугольник 70×95. Знаменатель — число уверенных точек до перекрытия. Метрика показывает устойчивость выхода. Анатомическая ошибка суставов по этой разметке неизвестна. Прогрев исключён. RTMPose получает готовую область человека. OpenPifPaf запущен на том же ноутбуке в Linux-контейнере с двумя вычислительными потоками. Загрузка машины и бэкенды различались.

## SCRUM-37. Координаты на полу

Четыре внешних угла штрафной площади определяют гомографию. Шесть контрольных точек — четыре угла площади ворот и два пересечения штрафной дуги с линией. Для кадра `field_yolo/images/train/frame_0_1.jpg` (1280×720) средняя ошибка — **0,160 м**, максимальная — **0,271 м**. Опорные размеры следуют правилам IFAB. Результат относится к этой области и ракурсу. Контроль координат оператора на полу не включает ошибку детекции лодыжек. [Разметка Kaggle](https://www.kaggle.com/datasets/hamzaboulahia/football-field-keypoints-dataset), [геометрия поля IFAB](https://www.theifab.com/laws/latest/the-field-of-play/)

Формат `eval/vision/pitch-floor.json` задаёт размер кадра и пары `[u, v, X, Y]` в пикселях и метрах. Для своего ракурса передайте `--floor cam_01=путь.json`. Координаты выдаются внутри опорного многоугольника при уверенной точке ноги и сохранённом соотношении сторон. Максимальная ошибка каждой загружаемой калибровки по отложенным точкам должна быть меньше 30 см.

## Работа на RTX 2050

В Windows с драйвером 616.92 YOLO26n-pose + ByteTrack по 100 полным кадрам C1 (960×540, вход модели 640, batch 1) дали **28,3 кадра/с**, медиану **34,3 мс** и P95 **44,9 мс**. В измерение входят подготовка кадра, модель, трекинг и формирование наблюдения. Замер начинается после декодирования JPEG и завершается перед классификацией и передачей кадра. Пиковое показание памяти всей платы по NVML составило 236 МиБ при исходных 131 МиБ. У модели RTMPose-s на 200 готовых областях человека медиана исполнения составила 7,46 мс. Профиль ONNX Runtime подтвердил работу DirectML на DXGI-адаптере RTX 2050.

В сквозной проверке два локальных сервера MJPEG воспроизводят синхронные ракурсы WILDTRACK. При отключении C1 API выдавал новые кадры C2, после восстановления C1 вновь вернул JPEG. В панели можно выбрать камеру. Снимок и поток используют один и тот же обезличенный JPEG. Исходный фон уменьшается до 8×5, найденные лица закрываются усреднённым цветом, скелет накладывается последним.

## SCRUM-33, 36, 61. Проверка трекинга

На фиксированной последовательности из 100 временных отметок WILDTRACK каждые 20 отметок переключается активный ракурс. Детекции YOLO и признаки OSNet вычисляются один раз для трёх конфигураций. Локальные номера независимы в каждом сегменте. IDF1 вычисляется при IoU ≥0,5. HOTA усредняется по 19 порогам IoU от 0,05 до 0,95. Неопределённый человек сохраняет локальный ключ для оценки. Результаты приведены в процентах. [TrackEval](https://github.com/JonathonLuiten/TrackEval)

| Конфигурация | IDF1 | HOTA | DetA | AssA |
| --- | ---: | ---: | ---: | ---: |
| Локальный ByteTrack | 23,04 | 16,57 | 12,16 | 23,08 |
| ByteTrack + OSNet | 20,84 | 15,24 | 12,24 | 19,53 |
| ByteTrack + OSNet + направленные окна | 19,69 | 14,49 | 12,25 | 17,75 |

Этот эксперимент не подтвердил прирост от Re-ID. У четырёх границ переключения не нашлось людей, чьи рамки сопоставились с эталоном непосредственно с обеих сторон. Отдельная проверка на размеченных рамках отделяет ошибку назначения номера от пропуска детекции. В 10 группах без калибровки из 115 переходов 5 сохранили номер, 1 получил чужой прежний номер, 66 остались неопределёнными, 43 получили новый номер. В фиксированных окнах наблюдения одного человека полный конвейер сохранил номер размеченного участника 14. Обе камеры выдали подтверждённый номер в 2 из 12 опытов.

На контролируемом пересечении YOLO и ByteTrack видели двух людей на всех 81 кадрах и сохранили номера 1 и 2. Это композиция двух фотографических фрагментов. На первых 180 оригинальных кадрах MOT17-02 получено 28 пересечений. Когда ByteTrack получил эталонные рамки со случайным порядком и без номеров, оба номера сохранились в 27 случаях. С YOLO26n на полных кадрах ни одна пара не прошла контроль IoU до и после пересечения. Следовательно, качество детекции дальних людей ограничивает этот сценарий. [MOTChallenge](https://motchallenge.net/data/MOT17/)

При калибровке нескольких камер в одной системе координат флаг `--shared-floor` дополнительно учитывает расстояние на полу. Используется радиус 0,6 м плюс 2 м/с на время перехода до 3 с. Если точка ноги отсутствует, остаётся оценка внешности. Для этой проверки первые 10 временных отметок WILDTRACK отведены под калибровку, остальные под оценку. Во время сопоставления эталонный глобальный ID в координатор не передаётся. Координаты сетки датасета имеют шаг 2,5 см. [Описание геометрии WILDTRACK](https://github.com/Chavdarova/WILDTRACK-toolkit)

На одинаковых 99 отложенных переходах с эталонными рамками общая плоскость дала 21 верный перенос и 8 чужих номеров. По одной внешности было 5 верных и 1 чужой. Это цена уменьшения неопределённости. В полном конвейере на этой отложенной группе сквозной перенос подтвердить не удалось. Проекции рамок WILDTRACK построены самими авторами набора из пространственной разметки, поэтому эта диагностическая оценка оптимистична для обычного детектора.

[Результаты прогонов, контрольные суммы и конфигурации](../eval/vision/results.json)

## Воспроизведение

Эксперименты используют RTMLib 0.0.16, ONNX Runtime 1.32.0 (CPU), Ultralytics 8.4.220, OpenPifPaf 0.13.11. Для сравнения треков используется реализация метрик TrackEval. Установите `rtmlib==0.0.16` и `trackeval==1.3.0` в экспериментальное окружение. Для Windows DirectML подключайте каталог провайдера только для GPU-прогона.

| Артефакт | Путь после скачивания | Источник |
| --- | --- | --- |
| YOLO26n-pose | `models/yolo26n-pose.pt` | [Официальный релиз](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt) |
| OSNet x0.25 MSMT17 | `data/osnet_x0_25_msmt17.onnx` | [Закреплённая версия](https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/1e22b925c70caa5591e9fab3f5540af8484bcad8/osnet_x0_25_msmt17.onnx) |
| RTMPose-s Body7 | извлечь `end2end.onnx` в `data/rtmpose.onnx` | [OpenMMLab](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip) |
| OpenPifPaf ShuffleNetV2k16 | `data/shufflenetv2k16-7189450a.pkl` | [Официальный релиз](https://github.com/openpifpaf/torchhub/releases/download/v0.13/shufflenetv2k16-210820-232500-cocokp-slurm726069-edge513-o10s-7189450a.pkl) |
| MOT17-02-FRCNN v1 | `data/mot17-02.zip` | [Kaggle](https://www.kaggle.com/datasets/kyoru4444/mot17-02-fcrnn) |

```bash
python -m scripts.fetch_wildtrack
python -m scripts.bench_pose yolo models/yolo26n-pose.pt --output data/pose-yolo.json
python -m scripts.bench_pose rtmpose data/rtmpose.onnx --output data/pose-rtmpose.json
docker build -f eval/vision/openpifpaf.Dockerfile -t chronopose-pif:0.13.11 eval/vision
mkdir -p data/pif-output
docker run --rm --network none -v "$PWD/scripts:/work/scripts:ro" -v "$PWD/data/wildtrack:/dataset:ro" -v "$PWD/data/shufflenetv2k16-7189450a.pkl:/weights.pkl:ro" -v "$PWD/data/pif-output:/out" chronopose-pif:0.13.11 python -m scripts.bench_pose openpifpaf /weights.pkl --root /dataset --output /out/metrics.json
python -m scripts.bench_tracking --output data/tracking-final.json
python -m scripts.check_handoff --output data/handoffs-final.json
python -m scripts.check_handoff --shared-floor --output data/handoffs-floor.json
python -m scripts.check_crossings --output data/crossings.json
python -m scripts.check_crossings --composite --output data/crossings-control.json
python -m scripts.check_crossings --reference-boxes --output data/crossings-reference.json
python -m scripts.bench_directml --output data/gpu-directml.json
python -m scripts.bench_vision_device --device dml:1 --model models/yolo26n-pose.onnx --output data/gpu-yolo.json
```
