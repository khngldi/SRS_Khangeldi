from __future__ import annotations

from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from .config import CONTAINER_GUIDE, UPLOAD_DIR
from .database import Base, engine, get_db
from .db_models import PointEvent, Prediction, User
from .ml import WasteClassifier
from .schemas import PointAdd, PointEventRead, PredictionRead, UserCreate, UserRead

app = FastAPI(
    title="EcoSort AI",
    description="AI waste sorting and ecological incentive system.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = WasteClassifier()


@app.on_event("startup")
def startup() -> None:
    Base.metadata.create_all(bind=engine)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_user_or_404(db: Session, user_id: int) -> User:
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Пользователь не найден")
    return user


def add_points(
    db: Session,
    user: User,
    points: int,
    reason: str,
    waste_class: str | None = None,
) -> PointEvent:
    user.points_total += points
    event = PointEvent(
        user_id=user.id,
        points=points,
        reason=reason,
        waste_class=waste_class,
    )
    db.add(event)
    return event


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "time": datetime.utcnow().isoformat(),
        "model": classifier.status(),
    }


@app.post("/model/reload")
def reload_model() -> dict[str, object]:
    return classifier.reload()


@app.post("/users", response_model=UserRead)
def create_user(payload: UserCreate, db: Session = Depends(get_db)) -> User:
    existing = db.query(User).filter(User.username == payload.username).first()
    if existing:
        raise HTTPException(status_code=409, detail="Такое имя пользователя уже занято")
    user = User(username=payload.username, email=payload.email)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@app.get("/users", response_model=list[UserRead])
def list_users(db: Session = Depends(get_db)) -> list[User]:
    return db.query(User).order_by(desc(User.points_total), User.username).all()


@app.get("/users/{user_id}", response_model=UserRead)
def read_user(user_id: int, db: Session = Depends(get_db)) -> User:
    return get_user_or_404(db, user_id)


@app.post("/points", response_model=PointEventRead)
def create_point_event(payload: PointAdd, db: Session = Depends(get_db)) -> PointEvent:
    user = get_user_or_404(db, payload.user_id)
    event = add_points(db, user, payload.points, payload.reason, payload.waste_class)
    db.commit()
    db.refresh(event)
    return event


@app.get("/points/{user_id}")
def get_points(user_id: int, db: Session = Depends(get_db)) -> dict[str, object]:
    user = get_user_or_404(db, user_id)
    events = (
        db.query(PointEvent)
        .filter(PointEvent.user_id == user.id)
        .order_by(desc(PointEvent.created_at))
        .limit(50)
        .all()
    )
    return {
        "user_id": user.id,
        "username": user.username,
        "points_total": user.points_total,
        "events": [
            {
                "id": event.id,
                "points": event.points,
                "reason": event.reason,
                "waste_class": event.waste_class,
                "created_at": event.created_at,
            }
            for event in events
        ],
    }


@app.get("/leaderboard", response_model=list[UserRead])
def leaderboard(
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[User]:
    return db.query(User).order_by(desc(User.points_total), User.username).limit(limit).all()


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    user_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    content = await file.read()
    try:
        image = Image.open(BytesIO(content)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Загруженный файл не является изображением") from exc

    original_name = Path(file.filename or "upload.jpg").name
    suffix = Path(original_name).suffix.lower() or ".jpg"
    saved_name = f"{uuid4().hex}{suffix}"
    upload_path = UPLOAD_DIR / saved_name
    upload_path.write_bytes(content)

    prediction = classifier.predict(image, original_name)
    guide = CONTAINER_GUIDE[prediction.label]
    awarded = int(guide["points"])

    user: User | None = None
    if user_id is not None:
        user = get_user_or_404(db, user_id)
        add_points(
            db,
            user,
            awarded,
            f"ИИ-сортировка отходов: {prediction.label}",
            prediction.label,
        )

    record = Prediction(
        user_id=user.id if user else None,
        image_filename=saved_name,
        predicted_class=prediction.label,
        confidence=prediction.confidence,
        container=str(guide["container"]),
        points_awarded=awarded if user else 0,
        model_source=prediction.model_source,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    if user:
        db.refresh(user)

    return {
        "prediction_id": record.id,
        "class": prediction.label,
        "confidence": round(prediction.confidence, 4),
        "confidence_percent": round(prediction.confidence * 100, 2),
        "container": guide["container"],
        "class_label": guide["label"],
        "description": guide["description"],
        "color": guide["color"],
        "eco_points_awarded": awarded if user else 0,
        "user_points_total": user.points_total if user else None,
        "model_source": prediction.model_source,
        "warning": prediction.warning,
    }


@app.get("/predictions", response_model=list[PredictionRead])
def list_predictions(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[Prediction]:
    return db.query(Prediction).order_by(desc(Prediction.created_at)).limit(limit).all()


@app.get("/statistics")
def statistics(db: Session = Depends(get_db)) -> dict[str, object]:
    class_counts = dict(
        db.query(Prediction.predicted_class, func.count(Prediction.id))
        .group_by(Prediction.predicted_class)
        .all()
    )
    point_sum = db.query(func.coalesce(func.sum(PointEvent.points), 0)).scalar() or 0
    total_predictions = db.query(func.count(Prediction.id)).scalar() or 0
    total_users = db.query(func.count(User.id)).scalar() or 0
    last_predictions = (
        db.query(Prediction)
        .order_by(desc(Prediction.created_at))
        .limit(10)
        .all()
    )
    sorted_counts = Counter(class_counts)
    return {
        "total_predictions": total_predictions,
        "total_users": total_users,
        "total_points": int(point_sum),
        "class_counts": class_counts,
        "top_class": sorted_counts.most_common(1)[0][0] if sorted_counts else None,
        "recent_predictions": [
            {
                "id": item.id,
                "class": item.predicted_class,
                "confidence": item.confidence,
                "points_awarded": item.points_awarded,
                "created_at": item.created_at,
                "model_source": item.model_source,
            }
            for item in last_predictions
        ],
        "container_guide": CONTAINER_GUIDE,
        "model": classifier.status(),
    }
