import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "backend" / "uploads"
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{(BASE_DIR / 'backend' / 'eco_sort.db').as_posix()}",
)
MODEL_PATH = MODEL_DIR / "waste_classifier.pth"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "trash",
]

CONTAINER_GUIDE = {
    "plastic": {
        "container": "Жёлтый контейнер для пластика",
        "label": "Пластик",
        "description": "Бутылки, упаковка и пластиковые контейнеры. Перед сдачей лучше очистить от остатков пищи.",
        "points": 12,
        "color": "#f4c430",
    },
    "paper": {
        "container": "Синий контейнер для бумаги",
        "label": "Бумага",
        "description": "Газеты, офисная бумага, тетради и чистая бумажная упаковка.",
        "points": 10,
        "color": "#2f80ed",
    },
    "glass": {
        "container": "Зелёный контейнер для стекла",
        "label": "Стекло",
        "description": "Стеклянные бутылки и банки без крышек. Осторожно с разбитым стеклом.",
        "points": 14,
        "color": "#219653",
    },
    "metal": {
        "container": "Серый контейнер для металла",
        "label": "Металл",
        "description": "Алюминиевые банки, металлические крышки, консервные банки.",
        "points": 15,
        "color": "#828282",
    },
    "cardboard": {
        "container": "Синий контейнер для бумаги и картона",
        "label": "Картон",
        "description": "Коробки и картонная упаковка. Сложите перед выбросом, если возможно.",
        "points": 11,
        "color": "#b7791f",
    },
    "organic": {
        "container": "Коричневый контейнер для органики",
        "label": "Органика",
        "description": "Пищевые остатки, растительные отходы и биоразлагаемые материалы.",
        "points": 8,
        "color": "#7a4f22",
    },
    "trash": {
        "container": "Чёрный контейнер для смешанных отходов",
        "label": "Смешанные отходы",
        "description": "Смешанные отходы, которые нельзя уверенно направить в переработку.",
        "points": 3,
        "color": "#333333",
    },
}
