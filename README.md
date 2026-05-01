# EcoSort AI

Полноценный локальный проект по теме: **"Жасанды интеллект негізінде қалдықтарды сұрыптау және экологиялық ынталандыру жүйесін әзірлеу"**.

Система классифицирует фото отходов по классам `plastic`, `paper`, `glass`, `metal`, `cardboard`, `organic`, `trash`, показывает контейнер для утилизации и начисляет eco-points пользователю.

## Датасет

Основной датасет уже скачан и объединён из двух открытых источников:

- Kaggle: https://www.kaggle.com/datasets/joebeachcapital/realwaste
- UCI: https://archive.ics.uci.edu/dataset/908/realwaste
- Paper: https://www.mdpi.com/2078-2489/14/12/633
- Дополнительный Kaggle balanced 6-class dataset: https://www.kaggle.com/datasets/zlatan599/garbage-dataset-classification

Сейчас в локальной папке `data/waste_dataset` подготовлено:

```text
cardboard   2675 images
glass       2920 images
metal       2874 images
organic      847 images
paper       2815 images
plastic     3209 images
trash       3313 images
```

Оригинальные папки RealWaste:

```text
RealWaste/
  Cardboard/
  Food Organics/
  Glass/
  Metal/
  Miscellaneous Trash/
  Paper/
  Plastic/
  Textile Trash/
  Vegetation/
```

Скрипт приводит их к структуре PyTorch `ImageFolder`:

```text
data/waste_dataset/
  cardboard/
  glass/
  metal/
  organic/
  paper/
  plastic/
  trash/
```

Маппинг классов:

- `Cardboard` -> `cardboard`
- `Food Organics`, `Vegetation` -> `organic`
- `Miscellaneous Trash`, `Textile Trash` -> `trash`
- `Glass`, `Metal`, `Paper`, `Plastic` сохраняют свои классы

Скачать и подготовить объединённый датасет:

```powershell
python scripts\download_all_datasets.py --sources uci-realwaste kaggle-balanced-6 --target data\waste_dataset
```

Показать все подключенные источники:

```powershell
python scripts\download_all_datasets.py --list
```

В `download_all_datasets.py` уже добавлены дополнительные источники для расширения:

- `uci-realwaste` - RealWaste UCI, 9 исходных классов, есть органика и trash
- `kaggle-balanced-6` - сбалансированный Kaggle-набор на 6 классов
- `kaggle-realwaste` - Kaggle mirror RealWaste
- `kaggle-garbage-12` - Garbage Classification, 12 классов
- `kaggle-garbage-v2` - Garbage Dataset v2, 10 классов

Скачать только UCI RealWaste без Kaggle:

```powershell
python scripts\download_all_datasets.py --sources uci-realwaste --target data\waste_dataset
```

Старый одиночный загрузчик RealWaste через Kaggle тоже оставлен:

```powershell
python scripts\download_dataset.py --target data\waste_dataset
```

Если датасет уже скачан вручную с Kaggle/UCI:

```powershell
python scripts\download_dataset.py --source C:\path\to\realwaste-main --target data\waste_dataset
```

Для быстрого теста можно ограничить количество изображений на класс:

```powershell
python scripts\download_all_datasets.py --sources uci-realwaste kaggle-balanced-6 --target data\waste_dataset --max-per-class 120
```

## Структура проекта

```text
.
  backend/
    main.py              FastAPI app and endpoints
    ml.py                PyTorch model loader and fallback predictor
    database.py          SQLAlchemy connection
    db_models.py         SQLite/PostgreSQL tables
    schemas.py           Pydantic schemas
    config.py            paths, classes, containers
  frontend/
    src/
      App.jsx            React pages
      api.js             API client
      styles.css         UI styles
    package.json
  notebooks/
    waste_classification_training.ipynb
  scripts/
    download_all_datasets.py
    download_dataset.py
    setup.ps1
    run_backend.ps1
    run_frontend.ps1
    run_all.ps1
  data/
  models/
  requirements.txt
```

## Установка

Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Или вручную:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend
npm install
cd ..
```

## Обучение модели

Модель уже можно обучать двумя способами: через готовый CLI-скрипт или через Jupyter Notebook.

Быстрое локальное обучение MobileNetV2 и сохранение checkpoint:

```powershell
python scripts\train_model.py `
  --data-dir data\waste_dataset `
  --model-out models\waste_classifier.pth `
  --metrics-out models\training_metrics.json `
  --architecture mobilenet_v2 `
  --epochs 5 `
  --batch-size 32 `
  --image-size 160 `
  --max-per-class 800
```

Этот режим обучает классификационную голову MobileNetV2 на сбалансированном подмножестве. В текущем запуске получено:

```text
train images: 4480
validation images: 1120
best validation accuracy: 79.46%
checkpoint: models/waste_classifier.pth
metrics: models/training_metrics.json
```

Для полного обучения на всех изображениях уберите `--max-per-class 800`. На CPU это заметно дольше.

Через notebook:

1. Запустите Jupyter Notebook:

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks\waste_classification_training.ipynb
```

2. Выполните cells сверху вниз.
3. Notebook обучит MobileNetV2 transfer learning модель, построит loss/accuracy графики, confusion matrix и сохранит:

```text
models/waste_classifier.pth
```

Backend автоматически читает этот checkpoint. Если backend уже запущен, можно нажать `Reload model` на странице Admin или вызвать:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/model/reload -Method POST
```

## Запуск

Запуск backend и frontend одной командой:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

Адреса:

- Frontend: http://127.0.0.1:5173
- Backend API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs

Отдельный запуск:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_backend.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_frontend.ps1
```

## API endpoints

- `POST /predict` - загрузка фото, классификация, контейнер, confidence, eco-points
- `POST /users` - создать пользователя
- `GET /users` - список пользователей
- `GET /users/{user_id}` - профиль пользователя
- `POST /points` - вручную начислить points
- `GET /points/{user_id}` - история points
- `GET /leaderboard` - рейтинг пользователей
- `GET /statistics` - агрегированная статистика
- `GET /predictions` - последние классификации
- `POST /model/reload` - перечитать `models/waste_classifier.pth`

Пример:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/users `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"username":"demo","email":"demo@example.com"}'
```

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/predict?user_id=1" `
  -Method POST `
  -Form @{ file = Get-Item "data\waste_dataset\plastic\plastic_00000.jpg" }
```

## База данных

По умолчанию используется SQLite:

```text
backend/eco_sort.db
```

Для PostgreSQL задайте переменную окружения перед запуском backend:

```powershell
$env:DATABASE_URL="postgresql+psycopg://user:password@localhost:5432/ecosort"
powershell -ExecutionPolicy Bypass -File scripts\run_backend.ps1
```

## Примечание о режиме без модели

До обучения `models/waste_classifier.pth` отсутствует. Backend всё равно запускается и возвращает `model_source: image_heuristic_fallback` или `filename_fallback`, чтобы веб-проект можно было проверить локально. Для реальной классификации выполните notebook и сохраните обученную модель.
