# Поза и краткоживущие треки

## Выбор модели позы · SCRUM-24

| Модель | Точки | Опубликованное качество | Время или пропускная способность у авторов | Лицензия кода | Источник |
| --- | ---: | --- | --- | --- | --- |
| YOLO26n-pose, 640 px | 17 | COCO val2017, AP 57,2 | 40,3 мс CPU ONNX, 1,8 мс T4 TensorRT | AGPL-3.0, доступна коммерческая лицензия | [Ultralytics](https://docs.ultralytics.com/tasks/pose/) |
| RTMPose-m | 17 | COCO, AP 75,8 | более 90 FPS на Intel i7-11700, более 430 FPS на GTX 1660 Ti | Apache-2.0 (MMPose) | [Авторы RTMPose](https://arxiv.org/abs/2303.07399), [MMPose](https://github.com/open-mmlab/mmpose) |
| OpenPifPaf ShuffleNetV2k16 | 17 | COCO val, AP 68,1 | 40 мс суммарно на GTX 1080 Ti | AGPL-3.0-or-later, дополнительные условия автора | [Таблица авторов](https://openpifpaf.github.io/), [лицензия](https://github.com/openpifpaf/openpifpaf/blob/main/LICENSE) |
| MediaPipe BlazePose GHUM Full | 33 | PCK@0,2 по 17 точкам, Yoga 95,5%, Dance 96,3%, HIIT 95,7% | 25 мс на Pixel 3 GPU, 27 мс на MacBook Pro 2017 | Apache-2.0 (MediaPipe) | [Google](https://chuoling.github.io/mediapipe/solutions/pose.html), [MediaPipe](https://github.com/google-ai-edge/mediapipe) |

У таблицы разные устройства, наборы и способы учёта детектора. YOLO выдаёт рамки и позы для нескольких людей за один вызов. Для RTMPose нужен детектор людей или заранее выделенная область. Измерения ChronoPose на общем входе и результаты при перекрытии вынесены в [протокол](../vision.md).

## Модели в приложении

YOLO26n-pose принимает BGR-кадр, ByteTrack продолжает локальную траекторию по движению и рамкам. В окклюзиях и при низкой частоте кадров возможна перестановка номеров. После потери трека классификатор начинает новое окно.

Опциональный OSNet x0.25 обучен на MSMT17. Вход RGB 128×256 с нормализацией ImageNet, выход 512 компонент. Входная рамка ограничена границами кадра, верхняя полоса маскируется. Похожие цвета одежды, поворот и перекрытие затрудняют сопоставление. Координатор усредняет признаки качественных наблюдений, хранит их только в памяти и отклоняет неоднозначные пары. Перенос порогов на другую площадку требует измерений. [Архитектура OSNet](https://arxiv.org/abs/1905.00953), [фиксированный ONNX](https://huggingface.co/anriha/osnet_x0_25_msmt17/tree/1e22b925c70caa5591e9fab3f5540af8484bcad8)
