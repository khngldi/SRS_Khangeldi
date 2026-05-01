from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CLASS_NAMES, MODEL_PATH

try:
    import torch
    from torchvision import models, transforms

    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - depends on local optional deps
    torch = None  # type: ignore[assignment]
    models = None  # type: ignore[assignment]
    transforms = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = str(exc)


@dataclass
class WastePrediction:
    label: str
    confidence: float
    model_source: str
    warning: str | None = None


def build_model(architecture: str, num_classes: int) -> torch.nn.Module:
    if not TORCH_AVAILABLE:
        raise RuntimeError(f"PyTorch is not available: {TORCH_IMPORT_ERROR}")

    architecture = architecture.lower()
    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == "vgg16":
        model = models.vgg16(weights=None)
        model.classifier[6] = torch.nn.Linear(model.classifier[6].in_features, num_classes)
        return model
    if architecture in {"mobilenet_v2", "mobilenetv2"}:
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")


class HeuristicWasteClassifier:
    def predict(self, image: Image.Image, filename: str | None = None) -> WastePrediction:
        lowered = (filename or "").lower()
        for label in CLASS_NAMES:
            if label in lowered:
                return WastePrediction(
                    label=label,
                    confidence=0.95,
                    model_source="filename_fallback",
                    warning="Файл обученной модели не найден; класс определён по имени файла.",
                )

        arr = np.asarray(image.resize((96, 96)).convert("RGB"), dtype=np.float32) / 255.0
        mean_r, mean_g, mean_b = arr.mean(axis=(0, 1))
        brightness = float(arr.mean())
        saturation = float((arr.max(axis=2) - arr.min(axis=2)).mean())
        edge_proxy = float(np.abs(np.diff(arr, axis=0)).mean() + np.abs(np.diff(arr, axis=1)).mean())

        label = "trash"
        confidence = 0.28
        if mean_g > mean_r * 1.08 and mean_g > mean_b * 1.08:
            label, confidence = "organic", 0.42
        elif mean_r > mean_b * 1.25 and mean_g > mean_b * 1.15 and brightness < 0.62:
            label, confidence = "cardboard", 0.39
        elif brightness > 0.72 and saturation < 0.18:
            label, confidence = "paper", 0.38
        elif saturation < 0.12 and edge_proxy > 0.09:
            label, confidence = "metal", 0.35
        elif mean_b > 0.33 and brightness > 0.45 and saturation < 0.28:
            label, confidence = "glass", 0.34
        elif saturation >= 0.22 and brightness > 0.35:
            label, confidence = "plastic", 0.33

        return WastePrediction(
            label=label,
            confidence=confidence,
            model_source="image_heuristic_fallback",
            warning="Файл обученной модели не найден; используется демонстрационная эвристика.",
        )


class WasteClassifier:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if TORCH_AVAILABLE
            else "cpu"
        )
        self.class_names = CLASS_NAMES.copy()
        self.model: torch.nn.Module | None = None
        self.architecture = "mobilenet_v2"
        self.image_size = 224
        self.heuristic = HeuristicWasteClassifier()
        self._load_model()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def _load_model(self) -> None:
        if not TORCH_AVAILABLE:
            return
        if not self.model_path.exists():
            return

        checkpoint = torch.load(self.model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.architecture = checkpoint.get("architecture", self.architecture)
            self.class_names = checkpoint.get("class_names", self.class_names)
            self.image_size = int(checkpoint.get("image_size", self.image_size))
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        model = build_model(self.architecture, len(self.class_names))
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self.model = model

    def reload(self) -> dict[str, object]:
        self.model = None
        self._load_model()
        return self.status()

    def status(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "model_path": str(self.model_path),
            "architecture": self.architecture,
            "class_names": self.class_names,
            "device": str(self.device),
            "torch_available": TORCH_AVAILABLE,
            "torch_error": TORCH_IMPORT_ERROR,
        }

    def _transform(self) -> transforms.Compose:
        if not TORCH_AVAILABLE:
            raise RuntimeError(f"PyTorch is not available: {TORCH_IMPORT_ERROR}")
        return transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def predict(self, image: Image.Image, filename: str | None = None) -> WastePrediction:
        image = image.convert("RGB")
        if self.model is None:
            return self.heuristic.predict(image, filename)

        tensor = self._transform()(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)
            confidence, index = torch.max(probabilities, dim=0)

        confidence_value = float(confidence.detach().cpu().item())
        if math.isnan(confidence_value):
            confidence_value = 0.0

        return WastePrediction(
            label=self.class_names[int(index.detach().cpu().item())],
            confidence=confidence_value,
            model_source=f"torch_{self.architecture}",
        )
