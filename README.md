# Сегментация птиц с U-Net

Модель принимает фотографию и сохраняет одноканальную PNG-маску в исходном размере. Белый пиксель обозначает птицу, чёрный — фон. Обученные веса входят в репозиторий. Результат лучшего чекпоинта на всех 1 406 изображениях val — **0,8331 среднего IoU**. [Фактический конфиг](results/04_refine/config.yaml) · [SHA‑256](weights/SHA256SUMS)

[Отчёт и графики](report.md) · [Ответы на вопросы](answers.md) · [Скачать веса](https://github.com/stpetrakov/birds-unet/raw/refs/heads/main/weights/best.pt) · [Открыть в Colab](https://colab.research.google.com/github/stpetrakov/birds-unet/blob/main/colab.ipynb)

## Установка и данные

Проверенная локальная среда — Python 3.12. Для оценки и предсказаний достаточно CPU. Для обучения можно выбрать MPS на Apple Silicon или CUDA на NVIDIA.

```bash
git clone https://github.com/stpetrakov/birds-unet.git
cd birds-unet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Скачайте [архив задания](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view?usp=drive_link). Команды ниже рассчитаны на архив с папкой `data` внутри.

```bash
python -m zipfile -e /path/to/data.zip ./dataset
DATA=./dataset/data
```

В `$DATA` должны находиться `train/images`, `train/gt`, `val/images` и `val/gt`. Изображение и маска сопоставляются по относительному пути без расширения. В архиве встречаются шесть значений яркости. Для основной оценки пиксель первого канала считается птицей при значении ровно 255. В отчёте отдельно показано влияние другого порога.

## Оценка и получение масок

```bash
python evaluate.py --data-root "$DATA" --checkpoint weights/best.pt --device auto
python predict.py --checkpoint weights/best.pt --images-dir /path/to/test/images --output-dir predictions --device auto
```

Для входа `test/images/Wren/001.jpeg` результатом будет `predictions/Wren/001.png`. Каталог изображений может содержать подпапки любой глубины. Достаточно файлов JPG, JPEG и PNG. Для новой выборки укажите отдельный пустой выходной каталог.

Для независимого пересчёта по сохранённым предсказаниям на val выполните

```bash
python predict.py --checkpoint weights/best.pt --images-dir "$DATA/val/images" --output-dir predictions-val
python scripts/score_png.py --pred-dir predictions-val --gt-dir "$DATA/val/gt"
```

## Повторение обучения

```bash
python train.py --config configs/01_bce.yaml --data-root "$DATA" --runs-dir runs
python train.py --config configs/02_dice.yaml --data-root "$DATA" --runs-dir runs
python train.py --config configs/03_finetune.yaml --data-root "$DATA" --runs-dir runs
python train.py --config configs/04_refine.yaml --data-root "$DATA" --runs-dir runs
python scripts/plot_history.py --runs-dir runs --output runs/learning-curves.png
```

Четвёртый эксперимент стартует с лучшей эпохи третьего, поэтому для него нужен файл `runs/03_finetune/best.pt`. При первом обучении torchvision загрузит официальный ImageNet-чекпоинт ResNet‑18. Запуск с готовыми весами работает офлайн. После каждой эпохи в `runs/<имя>/` записываются `last.pt` с состоянием оптимизатора, `best.pt` лучшей эпохи, `history.csv`, параметры и сведения о среде. Чтобы продолжить прерванное обучение, повторите ту же команду с `--resume`. Seed, разрешение, состав train, аугментации, функция потерь и скорости обучения заданы в YAML. Числа при повторном обучении могут немного различаться между платформами.

## Google Colab

Поместите архив в `MyDrive/birds-hw/data.zip`, откройте [ноутбук](colab.ipynb) и выполните ячейки по порядку. По умолчанию он оценивает готовые веса. Чтобы обучить все четыре варианта, выберите GPU и поставьте `train_all = True`. Ноутбук пишет чекпоинты и логи каждого запуска в `MyDrive/birds-hw/runs` и продолжает с последней сохранённой эпохи. Для закрытого набора укажите в `predict_images` путь к каталогу изображений.

## Ускоренный инференс

```bash
python benchmark.py --checkpoint weights/best.pt --data-root "$DATA" --device mps --optimized fused-fp16 --batch-size 16 --workers 2 --threads 4 --warmup 5 --repeats 3 --json benchmark.json
python predict.py --checkpoint weights/best.pt --images-dir /path/to/test/images --output-dir predictions-fast --device mps --mode fused-fp16 --batch-size 16
```

Эти команды повторяют режим замера на Apple M4 Pro. На NVIDIA укажите `--device cuda`, а для CPU используйте `--device cpu` и `fused` в качестве ускоренного режима.

Скрипт прогревает каждый режим и каждый встретившийся размер батча, чередует порядок запусков, синхронизирует GPU до и после измерения и сохраняет время каждого повтора. В измерение входит прямой проход и преобразование формата входного тензора. Чтение файлов, перенос на устройство, восстановление размера и запись PNG выполняются за пределами таймера. Оба режима получают один и тот же тензор из одного и того же батча и используют один чекпоинт. Результаты замера приведены в [отчёте](report.md).

## Проверка реализации

```bash
python -m unittest discover -s tests
python scripts/audit_masks.py --data-root "$DATA" --output mask-audit.json
python scripts/compare_postprocessing.py --checkpoint weights/best.pt --data-root "$DATA" --json postprocessing.json
```

Датасет и аугментации находятся в `data.py`, модель — в `model.py`, оптимизация — в `train.py`, преобразование логитов в маску и IoU — в `metrics.py`. Основной и ускоренный инференс используют общий код в `inference.py`.
