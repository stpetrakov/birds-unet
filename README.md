# Сегментация птиц с U-Net

Проект строит бинарную маску птицы по одной фотографии. Релиз **v2-rc1** объединяет две U-Net. На всех 1 406 изображениях val у выбранной комбинации **0,8498117602 среднего IoU** в режиме `fused-fp16` на Apple M4 Pro. Разметка для этой оценки — первый канал исходной маски, равный 255. [Расчёт на val](results/v2/compare-multiscale-early.json) · [Рецепт модели](configs/recipes/submission.yaml) · [Скачать веса](https://github.com/stpetrakov/birds-unet/releases/download/v2-rc1/submission.pt)

[Отчёт и графики](report.md) · [Ответы на вопросы](answers.md) · [Открыть в Google Colab](https://colab.research.google.com/github/stpetrakov/birds-unet/blob/v2-rc1/colab.ipynb)

## Установка и загрузка весов

Проверенная версия Python — 3.12. Команды выполняются из корня репозитория.

```bash
git clone --branch v2-rc1 --depth 1 https://github.com/stpetrakov/birds-unet.git
cd birds-unet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_weights.py
```

Скрипт скачивает `weights/submission.pt` и проверяет его размер и SHA‑256 по манифесту. Чекпоинт содержит оба энкодера и декодера. Для предсказаний достаточно готового файла. [Манифест](weights/submission.json)

## Оценка на val и предсказание

Скачайте архив задания и распакуйте в отдельную папку. Внутри `DATA` должны быть `train/images`, `train/gt`, `val/images` и `val/gt`. [Архив данных](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view?usp=drive_link)

```bash
python -m zipfile -e /path/to/data.zip ./dataset
DATA=./dataset/data
MODEL=weights/submission.pt
DEVICE=mps
MODE=fused-fp16

python evaluate.py --data-root "$DATA" --checkpoint "$MODEL" --device "$DEVICE" --mode "$MODE" --batch-size 6 --workers 2 --threads 4
python predict.py --images-dir /path/to/test/images --output-dir predictions --checkpoint "$MODEL" --device "$DEVICE" --mode "$MODE" --batch-size 6
```

Эти параметры повторяют режим исходного расчёта на MPS. Для NVIDIA задайте `DEVICE=cuda`, для CPU — `DEVICE=cpu` и `MODE=fused`. Значения в последних разрядах могут зависеть от устройства и режима вычислений.

Для закрытой выборки достаточно папки с изображениями JPG, JPEG или PNG. Вход `test/images/Wren/001.jpeg` даёт `predictions/Wren/001.png` исходной высоты и ширины. На выходе один канал со значениями 0 и 255. Для пересчёта метрики непосредственно по сохранённым маскам выполните

```bash
python predict.py --images-dir "$DATA/val/images" --output-dir predictions-val --checkpoint "$MODEL" --device "$DEVICE" --mode "$MODE" --batch-size 6
python scripts/score_png.py --pred-dir predictions-val --gt-dir "$DATA/val/gt" --json png-iou.json
```

## Обучение и сборка релизной модели

Путь к данным задаётся через `DATA`. Каждый запуск пишет конфигурацию, журнал эпох, `best.pt` и `last.pt` в отдельную папку `RUNS`. Для продолжения с последней эпохи добавьте `--resume` к той же команде. Ниже приведена цепочка, необходимая для релизной модели. Для 05 исходное расписание рассчитано на девять эпох, фактическое обучение остановлено после пятой.

```bash
RUNS=./runs
python train.py --config configs/03_finetune.yaml --data-root "$DATA" --runs-dir "$RUNS"
python train.py --config configs/04_refine.yaml --data-root "$DATA" --runs-dir "$RUNS"
python train.py --config configs/05_convnext.yaml --data-root "$DATA" --runs-dir "$RUNS" --stop-after-epoch 5
python train.py --config configs/07_dino.yaml --data-root "$DATA" --runs-dir "$RUNS"
python train.py --config configs/08_convnext_refine.yaml --data-root "$DATA" --runs-dir "$RUNS" --keep-epochs
python train.py --config configs/09_dino_refine.yaml --data-root "$DATA" --runs-dir "$RUNS" --keep-epochs
python scripts/package_multiview.py --recipe configs/recipes/submission.yaml --runs-dir "$RUNS" --storage-dtype fp32 --output "$RUNS/submission.pt"
```

Рецепт использует первую эпоху каждого из запусков 08 и 09. Флаг `--keep-epochs` сохраняет нужные снимки в `epochs/epoch-001.pt`. При сборке вещественные параметры сохраняются в FP32. FP16 используется при запуске ускоренного режима. Конфигурации архитектур, промежуточные уровни разметки и формулы потерь приведены в технической заметке. [Обучение 05–09](docs/experiments.md) · [Итоговый рецепт](configs/recipes/submission.yaml)

Для Google Colab загрузите архив в `MyDrive/birds-hw/data.zip`, включите GPU и выполните ячейки ноутбука. По умолчанию он скачивает веса релиза. При `train_all = True` чекпоинты и журналы обучения сохраняются на Drive после каждой эпохи. [Ноутбук](colab.ipynb)

## Сравнение скорости

```bash
python benchmark.py --checkpoint "$MODEL" --data-root "$DATA" --device "$DEVICE" --optimized "$MODE" --batch-size 6 --threads 4 --workers 2 --warmup 5 --repeats 3 --json benchmark-rc1.json
```

Обычный PyTorch и ускоренный режим получают один чекпоинт, одни батчи и одинаковую постобработку. Скрипт прогревает каждую форму батча, чередует режимы и синхронизирует устройство до и после прямого прохода. JSON содержит устройство, число изображений, время на изображение, IoU обоих вариантов и разницу. Подробности измерения на базовой модели 04 приведены в отчёте. [Методика и результаты](report.md#скорость)

## Проверка реализации

```bash
python -m unittest discover -s tests
python scripts/audit_masks.py --data-root "$DATA" --output mask-audit.json
python scripts/plot_history.py --runs-dir results --output curves.png
```
