from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserCreate(BaseModel):
    username: str = Field(min_length=2, max_length=80)
    email: EmailStr | None = None


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str | None
    points_total: int
    created_at: datetime


class PointAdd(BaseModel):
    user_id: int
    points: int = Field(ge=1, le=500)
    reason: str = Field(default="Ручное экологическое действие", max_length=300)
    waste_class: str | None = None


class PointEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    points: int
    reason: str
    waste_class: str | None
    created_at: datetime


class PredictionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int | None
    image_filename: str
    predicted_class: str
    confidence: float
    container: str
    points_awarded: int
    model_source: str
    created_at: datetime
