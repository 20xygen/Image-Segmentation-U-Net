# Сегментация птиц

U-Net для бинарной сегментации птиц. Сравнение двух энкодеров ResNet и EfficientNet-B3, предобученных на ImageNet. Декодер обучается с нуля

## Файлы проекта

- `dataset.py`, `model.py` и `metrics.py` - подготовка данных, U-Net, лосс и подсчет IoU
- `train.py`, `configs/` и `utils.py` - обучение, YAML-конфигурации экспериментов и общие функции
- `inference.py` и `benchmark.py` - получение PNG-масок, оценка и замер скорости инференса
- `plot_runs.py` и `results/` - построение графиков, истории обучения, логи TensorBoard и результаты проверок
- `weights/best.pt` - веса лучшего EfficientNet-B3
- `analysis.ipynb` - подсчет изображений и проверка значений в масках
- `README.md`, `report.md` и `answers.md` - команды запуска, отчет об экспериментах и контрольные вопросы
- `requirements.txt` и `.gitignore` - зависимости и правила исключения файлов из Git

## Локальный запуск

Запускайте команды из корня проекта. Нужен Python от 3.10 до 3.13 с модулем `venv`

Windows (PowerShell)

```powershell
python -m venv .venv
Set-Alias python (Resolve-Path .\.venv\Scripts\python.exe)
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Linux (bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Для NVIDIA GPU при установке `torch` и `torchvision` используйте [индекс подходящей сборки CUDA](https://pytorch.org/get-started/previous-versions/#v271). Для CUDA 11.8 это `https://download.pytorch.org/whl/cu118`. При запуске устройство выбирается автоматически, его можно задать через `--device cuda` или `--device cpu`

Распакуйте архив. `--data-root` указывает на папку, в которой лежат `train` и `val`. В командах ниже это `data/data`, для архива с одним уровнем вложенности укажите `data`

## Обучение

```bash
python train.py --config configs/resnet18_192.yaml --data-root data/data --runs-dir runs --device cpu
python train.py --config configs/resnet34_256.yaml --data-root data/data --runs-dir runs --device cuda
python train.py --config configs/efficientnet_b3_288.yaml --data-root data/data --runs-dir runs --device cuda
python train.py --config configs/resnet34_256_colab.yaml --data-root data/data --runs-dir runs --device cuda
```

Первый запуск каждой модели загружает ImageNet-веса энкодера. В `runs/<эксперимент>/` сохраняются использованный YAML, `best.pt` с лучшим IoU на val, `last.pt` с состоянием оптимизатора и история метрик. Чтобы продолжить с конца последней сохраненной эпохи, повторите команду с `--resume`. Для обучения с нуля укажите новый `--runs-dir`

```bash
python -m tensorboard.main --logdir runs
python plot_runs.py runs/resnet18_192/history.json runs/resnet34_256/history.json runs/efficientnet_b3_288/history.json runs/resnet34_256_colab/history.json
```

В TensorBoard во вкладке Scalars есть лосс на train, IoU на val и learning rate

В Colab запустите ту же команду с `--device cuda`. Укажите `--data-root` на распакованные в среду данные, а `--runs-dir` на папку в подключенном Google Drive, чтобы логи и веса сохранялись после перезапуска

## Результаты

Подробности, графики и замеры в [report.md](report.md). Контрольные вопросы в [answers.md](answers.md)

Готовый чекпоинт лежит в [weights/best.pt](weights/best.pt). Это EfficientNet-B3 с 11-й эпохи. Его [конфигурация обучения](results/efficientnet_b3_288/config.yaml) и [история на val](results/efficientnet_b3_288/history.json) также есть в репозитории. Модель загружается из этого файла без переобучения

Сохраненные логи экспериментов можно открыть командой `python -m tensorboard.main --logdir results`

Оценка на val

```bash
python inference.py --weights weights/best.pt --images data/data/val/images --masks data/data/val/gt --mode fused --image-size 352 --threshold 0.4 --flip
```

При этих настройках IoU на 1406 изображениях val составляет 0.8455

Маски для новой папки изображений

```bash
python inference.py --weights weights/best.pt --images test/images --output-dir predictions --mode fused --image-size 352 --threshold 0.4 --flip
```

В `predictions` получатся PNG исходного размера со значениями 0 и 255. Например, `test/images/птица/001.jpeg` соответствует `predictions/птица/001.png`. Если есть маски test, можно проверить сохраненные предсказания

```bash
python inference.py --images test/images --masks test/gt --predictions predictions
```

## Ускорение инференса

```bash
python benchmark.py --weights weights/best.pt --data-root data/data --device cuda --batch-size 8 --fast-mode amp --result runs/benchmark_repeat.json
```

Этот замер сравнивает FP32 и AMP на CUDA при входе 288 и пороге 0.5. Используются один чекпоинт и одинаковые батчи. Время считается для прямого прохода по готовым тензорам с прогревом и синхронизацией CUDA. [Сохраненные результаты на Tesla T4](results/benchmark_colab.json)

Для сравнения `fused` с обычным PyTorch при итоговых настройках предсказания можно запустить замер на CPU

```bash
python benchmark.py --weights weights/best.pt --data-root data/data --device cpu --batch-size 8 --workers 0 --threads 4 --fast-mode fused --image-size 352 --threshold 0.4 --flip --result runs/benchmark_cpu.json
```

## Использование ИИ

ИИ помог реализовать некоторый безыдейный код, подготовить (в будущем подправленную) версию README по моему черновику, подготовить черновую версию некоторых абзацев отчета. При ответах на контрольные вопросы не использовался. В общем, использовал ИИ в рамках ограничений на полный балл
