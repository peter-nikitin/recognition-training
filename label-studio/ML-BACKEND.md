# Запуск PP-OCRv5 из Label Studio

Пилотный backend читает цифры в вырезках с полем 20% вокруг сохранённых рамок детектора. Входы — JPEG выборки Крылатского, архивный `geometry.json` и четыре файла модели. Код проверяет контрольные суммы весов и словаря. При вызове распознавание выполняется заново по пикселям JPEG. Ручная разметка не используется для распознавания.

Из корня `recognition-training` установи зависимости в окружение Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r recognizer/requirements.txt
```

Укажи локальные пути и запусти backend:

```sh
BIB_ARCHIVE=/absolute/path/to/photo-prjct/var/bib-search
.venv/bin/python -m recognizer.label_studio_backend \
  --photos-dir "$BIB_ARCHIVE/krylatskoye-helmet-holdout-100/photos" \
  --geometry "$BIB_ARCHIVE/krylatskoye-helmet-holdout-eval-001/geometry.json" \
  --models-dir "$BIB_ARCHIVE/ocr-extra-holdout-100/runtime/models"
```

Для локального пилота Label Studio и backend опубликованы на `127.0.0.1`. Label Studio по умолчанию блокирует локальные адреса для ML-подключений. При запуске этого доверенного локального экземпляра явно разреши их для ML Backend, указав прежнюю папку JPEG:

```sh
RECOGNITION_PHOTOS_DIR=/absolute/path/to/photos RECOGNITION_ML_BLOCK_LOCAL_IP=false \
  docker compose -f label-studio/compose.yaml up -d
```

Настройка действует на все ML-подключения этого экземпляра. При обычном запуске Compose блокировка местных адресов для ML Backend включена.

В проекте Крылатского в **Settings → Machine Learning** подключи URL `http://host.docker.internal:19090` для Label Studio в Docker Desktop. В **Data Manager** выдели несколько кадров и выбери **Actions → Retrieve Predictions**. Результат появится с версией `PP-OCRv5 · Поиск текста + 20% · live v1`. Label Studio пропускает кадры, у которых уже есть результат этой версии.

Backend рассчитан на кадры из указанного `geometry.json`. Для работы с новой папкой потребуется получить рамки детектора на этих фотографиях. JPEG, архивные данные и веса хранятся локально.

В Label Studio 1.23.0 добавление локального backend может вернуть HTTP 403 на шаге автоматического создания webhook. Запись подключения при этом уже может быть сохранена. Проверь список ML Backend перед повторной регистрацией. Действие Retrieve Predictions проверено на трёх кадрах без webhook.
