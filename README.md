# Сегментация птиц с U-Net

Релиз **v2** предсказывает бинарную маску птицы по одной фотографии. На всех **1 406 изображениях val** скачанные веса дали **0,850557 среднего IoU** в обычном PyTorch на Apple M4 Pro. В ускоренном режиме результат **0,850554** подтвердился независимым пересчётом по сохранённым PNG. [Проверка скачанных весов](results/v2/evaluation.json) · [Пересчёт по PNG](results/v2/png-score.json)

Модель объединяет две U-Net. Готовый чекпоинт содержит оба энкодера и декодера. [Скачать веса](https://github.com/stpetrakov/birds-unet/releases/download/v2/submission.pt) · [Рецепт модели](configs/recipes/submission.yaml)

[Отчёт и графики](report.md) · [Ответы на вопросы](answers.md) · [Открыть в Google Colab](https://colab.research.google.com/github/stpetrakov/birds-unet/blob/v2/colab.ipynb)

## Установка и загрузка весов

Проверенная версия Python — 3.12. Команды выполняются из корня репозитория.

```bash
git clone --branch v2 --depth 1 https://github.com/stpetrakov/birds-unet.git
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
python scripts/average_checkpoints.py --output "$RUNS/09_dino_refine/avg.pt" "$RUNS/09_dino_refine/epochs/epoch-001.pt" "$RUNS/09_dino_refine/epochs/epoch-002.pt" "$RUNS/09_dino_refine/epochs/epoch-003.pt"
python scripts/package_multiview.py --recipe configs/recipes/submission.yaml --runs-dir "$RUNS" --storage-dtype fp32 --output "$RUNS/submission.pt"
```

Состав рецепта — ConvNeXt (08) — эпоха 3 и ResNet-18 с DINO (09) — среднее эпох 1, 2, 3. Снимки эпох создаются аргументом `--keep-epochs`. Вещественные параметры упаковываются в FP32. Функции потерь и порядок обучения описаны в технической заметке. [Обучение](docs/experiments.md) · [Итоговый рецепт](configs/recipes/submission.yaml)

Для Google Colab загрузите архив в `MyDrive/birds-hw/data.zip`, включите GPU и выполните ячейки ноутбука. По умолчанию он скачивает веса релиза. При `train_all = True` чекпоинты и журналы обучения сохраняются на Drive после каждой эпохи. [Ноутбук](colab.ipynb)

## Сравнение скорости

```bash
python benchmark.py --checkpoint "$MODEL" --data-root "$DATA" --device "$DEVICE" --optimized "$MODE" --batch-size 6 --threads 4 --workers 2 --warmup 5 --repeats 3 --sample-size 192 --sample-seed 41 --json benchmark-final.json
```

Обычный PyTorch и ускоренный режим получают один чекпоинт, одни батчи и одинаковую постобработку. Скрипт прогревает каждую форму батча, чередует режимы и синхронизирует устройство до и после прямого прохода. JSON содержит устройство, число изображений, время на изображение, IoU обоих вариантов и разницу. На Apple M4 Pro для 192 изображений при seed 41 получилось 122,47 мс/фото в `eager` и 110,98 мс/фото в `fused-fp16`, ускорение 1,103×. [Протокол замера](results/v2/benchmark.json) [Методика и результаты](report.md#скорость)

## Проверка реализации

```bash
python -m unittest discover -s tests
python scripts/audit_masks.py --data-root "$DATA" --output mask-audit.json
python scripts/plot_history.py --runs-dir results --output curves.png
```
