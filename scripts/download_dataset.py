from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KAGGLE_DATASET = "joebeachcapital/realwaste"
DATASET_URL = "https://www.kaggle.com/datasets/joebeachcapital/realwaste"

LABEL_MAP = {
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "food organics": "organic",
    "vegetation": "organic",
    "miscellaneous trash": "trash",
    "textile trash": "trash",
}

TARGET_CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "trash",
]


def download_with_kagglehub() -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Run: pip install -r requirements.txt"
        ) from exc

    path = kagglehub.dataset_download(KAGGLE_DATASET)
    return Path(path)


def find_labeled_directories(root: Path) -> dict[str, list[Path]]:
    labeled: dict[str, list[Path]] = {name: [] for name in TARGET_CLASSES}
    for directory in root.rglob("*"):
        if not directory.is_dir():
            continue
        normalized_name = directory.name.strip().lower().replace("_", " ")
        target_label = LABEL_MAP.get(normalized_name)
        if not target_label:
            continue
        if any(item.suffix.lower() in IMAGE_EXTENSIONS for item in directory.iterdir() if item.is_file()):
            labeled[target_label].append(directory)
    return {label: dirs for label, dirs in labeled.items() if dirs}


def iter_images(directories: Iterable[Path]) -> Iterable[Path]:
    for directory in directories:
        for item in sorted(directory.iterdir()):
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                yield item


def normalize_dataset(source: Path, target: Path, max_per_class: int | None = None) -> dict[str, int]:
    source = source.resolve()
    target = target.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source dataset folder does not exist: {source}")

    labeled_dirs = find_labeled_directories(source)
    missing = [name for name in TARGET_CLASSES if name not in labeled_dirs]
    if missing:
        found = ", ".join(sorted(labeled_dirs)) or "none"
        raise RuntimeError(
            f"Cannot find required class folders {missing}. Found mapped classes: {found}. "
            "Expected RealWaste folders such as Cardboard, Food Organics, Glass, Metal, "
            "Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation."
        )

    target.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for label in TARGET_CLASSES:
        output_dir = target / label
        output_dir.mkdir(parents=True, exist_ok=True)
        for old_file in output_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in IMAGE_EXTENSIONS:
                old_file.unlink()

        count = 0
        for image_path in iter_images(labeled_dirs[label]):
            if max_per_class is not None and count >= max_per_class:
                break
            output_name = f"{label}_{count:05d}{image_path.suffix.lower()}"
            shutil.copy2(image_path, output_dir / output_name)
            count += 1
        counts[label] = count
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download RealWaste and normalize it to waste classification folders."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Existing RealWaste folder. If omitted, the script downloads Kaggle dataset joebeachcapital/realwaste.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("data") / "waste_dataset",
        help="Output ImageFolder dataset directory.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap for quick experiments, for example 120.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source
    if source is None:
        print(f"Downloading Kaggle dataset: {KAGGLE_DATASET}")
        print(f"Dataset page: {DATASET_URL}")
        source = download_with_kagglehub()
    else:
        source = source.resolve()

    counts = normalize_dataset(source, args.target, args.max_per_class)
    print(f"Normalized dataset saved to: {args.target.resolve()}")
    for label, count in counts.items():
        print(f"{label:10s} {count:5d} images")


if __name__ == "__main__":
    main()
