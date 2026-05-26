# Определение суммарного номинала монет по фотографии

Репозиторий организован вокруг рабочей версии `v0_baseline`.

Эта версия решает простой случай:

1. камера смотрит сверху;
2. монеты не касаются друг друга;
3. фон простой и светлый;
4. номинал определяется по размеру и простому цветовому признаку.

Для текущего масштаба проекта оставлены только два основных документа:

1. `README.md` - описание проекта, структура и команды запуска.
2. `ASSUMPTIONS_V0_BASELINE.md` - допущения и условия съемки для текущей версии.

## Структура проекта

```text
.
|-- scripts/
|   |-- run_v0_baseline.py
|   `-- run_v0_reference_calibration.py
|-- coin_counter/
|   |-- __init__.py
|   `-- v0_baseline/
|       |-- calibration_cli.py
|       |-- __init__.py
|       |-- classify.py
|       |-- cli.py
|       |-- config.py
|       |-- detect.py
|       |-- models.py
|       |-- pipeline.py
|       |-- preprocess.py
|       `-- visualize.py
|-- configs/
|   `-- v0_baseline/
|       `-- calibration.example.json
|-- data/
|   |-- calibration/
|   |   `-- v0_baseline/
|   |       |-- 1_etalon.png
|   |       |-- 2_etalon.png
|   |       |-- 5_etalon.png
|   |       `-- 10_etalon.png
|   `-- samples/
|       `-- image_1.png
|-- ASSUMPTIONS_V0_BASELINE.md
`-- requirements.txt
```

Папка `output/` не хранится в репозитории: она создается автоматически при запуске скриптов, если нужно сохранить разметку, маски или JSON-результат.

## Что делает `v0_baseline`

1. Загружает изображение и при необходимости уменьшает его.
2. Переводит изображение в оттенки серого.
3. Сглаживает шум через `GaussianBlur`.
4. Ищет границы через `Canny`.
5. Строит бинарную маску объектов на светлом фоне.
6. Ищет кандидатов на монеты через комбинацию `HoughCircles` и контуров.
7. Фильтрует кандидатов по радиусу, площади, круглости и заполненности описанной окружности.
8. Уточняет простую цветовую группу монеты: золотистая или серебристая.
9. Сопоставляет радиус кандидата с эталонными радиусами монет внутри своей цветовой группы.
10. Считает сумму по уверенно распознанным монетам.
11. Сохраняет визуализацию с подписями.

## Быстрый запуск

1. Установить зависимости:

```bash
pip install -r requirements.txt
```

2. Подготовить или отредактировать файл калибровки:

`configs/v0_baseline/calibration.example.json`

3. Если нужно автоматически оценить `reference_radius_px` по эталонным снимкам из `data/calibration/v0_baseline/`, запустить:

```bash
python scripts/run_v0_reference_calibration.py --debug-dir output/calibration_debug
```

Если `python` не находится:

```bash
py scripts/run_v0_reference_calibration.py --debug-dir output/calibration_debug
```

После запуска:

1. Берутся файлы из `data/calibration/v0_baseline/`.
2. Для каждой монеты вычисляется `reference_radius_px`.
3. В консоль выводятся готовые значения.
4. Эти значения нужно вставить в `configs/v0_baseline/calibration.example.json`.
5. В `output/calibration_debug` сохраняются изображения с разметкой и масками для проверки.

4. Запустить основную версию:

```bash
python scripts/run_v0_baseline.py --image data/samples/image_1.png --annotated-output output/annotated.jpg --edges-output output/edges.png --json-output output/result.json
```
