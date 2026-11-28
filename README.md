# Recognition Training

Первый этап — ручная разметка стартовых номеров в Label Studio Community Edition. Label Studio хранит задания и разметку. JPEG остаются в локальной папке и подключаются только для чтения.

## Локальный запуск

Из корня репозитория:

```sh
export RECOGNITION_PHOTOS_DIR=/absolute/path/to/photos
docker compose -f label-studio/compose.yaml up -d
```

1. Открой [Label Studio](http://127.0.0.1:18080) и создай локальную учётную запись.
2. Создай проект для пилотного мероприятия. В настройках Labeling Interface открой редактор кода и вставь содержимое [label-config.xml](label-studio/label-config.xml).
3. В настройках Cloud Storage добавь источник Local Files с абсолютным путём `/photos/previews`, выбери импорт файлов как изображений и запусти синхронизацию.
4. Обведи всю строку цифр. Для читаемой области введи цифры, включая ведущие нули. Нечитаемую область отметь отдельной меткой. Для пустого кадра выбери «Стартовых номеров нет». Отправь разметку кнопкой Submit.
5. Экспортируй проект в полном формате JSON. Проверь `data.image`, прямоугольники, строки номеров и статус кадра.

Остановка через `docker compose -f label-studio/compose.yaml stop` сохраняет данные в томе. При следующем запуске укажи ту же папку фотографий.

[Спецификация пилота](label-studio/SPEC.md)

[Запуск OCR из Label Studio](label-studio/ML-BACKEND.md)

[Полный прогон и оценка Крылатского](datasets/krylatskoye-helmet-100/README.md)
