# Контроль Крылатского · номера на шлемах · 100 кадров

`manifest.json` фиксирует состав и порядок выборки, размеры и SHA-256 каждого JPEG. `reference.json` фиксирует ручную разметку и отдельно отмечает подтверждённый номер под седлом. `geometry.json` содержит рамки исходного детектора, сведённые к координатам вырезок. Исходные JPEG и веса остаются на диске.

Снимок взят из `photo-prjct/var/bib-search/krylatskoye-helmet-holdout-eval-001`. SHA-256 исходных `labels.json` и `geometry.json` соответственно `11932177599481e0572a9880854885ff28328f540860af19af4f2e7ee7f719db` и `f1aef79c0fd0523929a5c06b2a8807e1e852042f4e6c8f7b8055daff49b87ff4`. Протокол проверяет 41 кадр с читаемым номером на шлеме и 59 контрольных кадров. Совпадение учитывает строку и геометрию, как в исходном отчёте. Номер `129` на `MIR_8156.jpg` отнесён к номеру под седлом по ручной проверке исходного прогона.

## Запуск

Из корня `recognition-training` в [окружении OCR](../../label-studio/ML-BACKEND.md):

```sh
BIB_ARCHIVE=/absolute/path/to/photo-prjct/var/bib-search
RUN=kr-helmet-context20-001
.venv/bin/python -m recognizer.holdout run --run-id "$RUN" \
  --photos-dir "$BIB_ARCHIVE/krylatskoye-helmet-holdout-100/photos" \
  --models-dir "$BIB_ARCHIVE/ocr-extra-holdout-100/runtime/models"
.venv/bin/python -m recognizer.holdout evaluate \
  --predictions "runs/$RUN/predictions.json" --output "runs/$RUN/evaluation.json"
```

Команда сохраняет результаты всех кадров, включая кадры без принятых чтений. В предсказания входят идентификатор запуска, ревизия Git, контрольные суммы исходников, входов и моделей, параметры и время. Отчёт хранит контрольные суммы предсказаний и эталона и результаты по кадрам. Для нового запуска выбери новый `RUN`. Файлы с результатами хранятся в локальной папке `runs/`.

## От JPEG до номера

Для полной цепочки установи зависимости командой `.venv/bin/python -m pip install -r recognizer/detector-requirements.txt`. В каталоге, указанном в `--detector-models-dir`, должны быть два файла:

- `object_detection_yolox_2022nov.onnx` из `photo-prjct-experiments/apparel-prototype/runs/models/`. Он находит велосипедистов и велосипеды.
- `p2.pth` из `photo-prjct/var/bib-search/bib-plate-rider-sputnik-001/models/`. Он выделяет таблички в найденных областях. При отсутствии людей детектор обрабатывает весь кадр.

Контрольные суммы этих файлов проверяются при запуске. На Mac проверка выполнялась на CPU.

```sh
DETECTOR_MODELS=/absolute/path/to/detector-models
RUN=kr-helmet-full-001
.venv/bin/python -m recognizer.holdout run --run-id "$RUN" \
  --photos-dir "$BIB_ARCHIVE/krylatskoye-helmet-holdout-100/photos" \
  --models-dir "$BIB_ARCHIVE/ocr-extra-holdout-100/runtime/models" \
  --detector-models-dir "$DETECTOR_MODELS"
.venv/bin/python -m recognizer.holdout evaluate \
  --predictions "runs/$RUN/predictions.json" --output "runs/$RUN/evaluation.json"
```

С `--detector-models-dir` рамки и время каждого этапа записываются в новый прогон. Оценка берёт рамки из этого прогона. Команда без флага воспроизводит контроль с архивной геометрией.

Для произвольных JPEG можно использовать команду `jpeg_pipeline`. Она принимает один или несколько файлов и сохраняет рамки и номера в JSON в пикселях декодированного изображения.

```sh
.venv/bin/python -m recognizer.jpeg_pipeline \
  --detector-models-dir "$DETECTOR_MODELS" \
  --models-dir "$BIB_ARCHIVE/ocr-extra-holdout-100/runtime/models" \
  --output readings.json frame.jpg
```

## Загрузка в Label Studio

Кадры должны быть уже импортированы в проект с `data.frame_id`. Передай значение заголовка авторизации в переменной `LABEL_STUDIO_TOKEN` в формате `Bearer …` или `Token …`, в зависимости от доступного типа токена.

```sh
.venv/bin/python -m recognizer.holdout publish \
  --predictions "runs/$RUN/predictions.json" --project 2
```

Кадры сопоставляются по `frame_id`. Для каждой версии прогона и кадра сохраняется одно предсказание. Повторная публикация с теми же данными пропускает существующие записи. Если под этой версией уже лежит другой результат, команда останавливается с ошибкой.
