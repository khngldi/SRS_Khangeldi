from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TARGET_CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "trash",
]

CLASS_ALIASES = {
    "cardboard": "cardboard",
    "card board": "cardboard",
    "paper": "paper",
    "metal": "metal",
    "plastic": "plastic",
    "glass": "glass",
    "brown-glass": "glass",
    "green-glass": "glass",
    "white-glass": "glass",
    "brown glass": "glass",
    "green glass": "glass",
    "white glass": "glass",
    "food organics": "organic",
    "food-organics": "organic",
    "biological": "organic",
    "biological waste": "organic",
    "organic": "organic",
    "organic waste": "organic",
    "vegetation": "organic",
    "o": "organic",
    "miscellaneous trash": "trash",
    "general trash": "trash",
    "trash": "trash",
    "trash/other": "trash",
    "other": "trash",
    "textile trash": "trash",
    "textile": "trash",
    "clothes": "trash",
    "shoes": "trash",
    "battery": "trash",
    "batteries": "trash",
}


@dataclass(frozen=True)
class DatasetSource:
    key: str
    name: str
    kind: str
    url: str | None = None
    kaggle_slug: str | None = None
    license: str | None = None


SOURCES = {
    "uci-realwaste": DatasetSource(
        key="uci-realwaste",
        name="RealWaste UCI",
        kind="zip",
        url="https://cdn.uci-ics-mlr-prod.aws.uci.edu/908/realwaste.zip",
        license="CC BY 4.0",
    ),
    "kaggle-realwaste": DatasetSource(
        key="kaggle-realwaste",
        name="RealWaste Kaggle mirror",
        kind="kaggle",
        kaggle_slug="joebeachcapital/realwaste",
        license="CC BY 4.0",
    ),
    "kaggle-garbage-12": DatasetSource(
        key="kaggle-garbage-12",
        name="Garbage Classification 12 classes",
        kind="kaggle",
        kaggle_slug="mostafaabla/garbage-classification",
        license="check Kaggle dataset page",
    ),
    "kaggle-balanced-6": DatasetSource(
        key="kaggle-balanced-6",
        name="Garbage Images Dataset 2000/class",
        kind="kaggle",
        kaggle_slug="zlatan599/garbage-dataset-classification",
        license="MIT",
    ),
    "kaggle-garbage-v2": DatasetSource(
        key="kaggle-garbage-v2",
        name="Garbage Dataset v2",
        kind="kaggle",
        kaggle_slug="sumn2u/garbage-classification-v2",
        license="MIT",
    ),
}


def normalize_label(name: str) -> str | None:
    normalized = name.strip().lower().replace("_", " ").replace("-", "-")
    normalized = " ".join(normalized.split())
    return CLASS_ALIASES.get(normalized)


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using cached file: {destination}")
        return

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", "0"))
        downloaded = 0
        with destination.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                file.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\rDownloading {destination.name}: {pct:5.1f}%", end="")
        print()


def extract_zip(zip_path: Path, destination: Path) -> Path:
    marker = destination / ".extracted"
    if marker.exists():
        print(f"Using extracted folder: {destination}")
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination)
    marker.write_text("ok", encoding="utf-8")
    return destination


def download_kaggle(source: DatasetSource, raw_dir: Path) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("kagglehub is required. Run: pip install -r requirements.txt") from exc
    if not source.kaggle_slug:
        raise ValueError(f"Missing Kaggle slug for {source.key}")
    path = Path(kagglehub.dataset_download(source.kaggle_slug))
    target = raw_dir / source.key
    if not target.exists():
        shutil.copytree(path, target)
    return target


def fetch_source(source: DatasetSource, raw_dir: Path) -> Path:
    if source.kind == "zip":
        if not source.url:
            raise ValueError(f"Missing URL for {source.key}")
        zip_path = raw_dir / f"{source.key}.zip"
        download_file(source.url, zip_path)
        return extract_zip(zip_path, raw_dir / source.key)
    if source.kind == "kaggle":
        return download_kaggle(source, raw_dir)
    raise ValueError(f"Unsupported source type: {source.kind}")


def find_image_dirs(root: Path) -> list[tuple[Path, str]]:
    result: list[tuple[Path, str]] = []
    for directory in root.rglob("*"):
        if not directory.is_dir():
            continue
        label = normalize_label(directory.name)
        if not label:
            continue
        has_images = any(
            item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            for item in directory.iterdir()
        )
        if has_images:
            result.append((directory, label))
    return result


def iter_images(directory: Path) -> Iterable[Path]:
    for item in sorted(directory.iterdir()):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            yield item


def clear_target(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for label in TARGET_CLASSES:
        label_dir = target_dir / label
        if label_dir.exists():
            shutil.rmtree(label_dir)
        label_dir.mkdir(parents=True, exist_ok=True)


def merge_sources(
    source_roots: list[tuple[DatasetSource, Path]],
    target_dir: Path,
    max_per_class: int | None,
) -> dict[str, int]:
    clear_target(target_dir)
    counters = {label: 0 for label in TARGET_CLASSES}
    per_source: dict[str, dict[str, int]] = {}

    for source, root in source_roots:
        per_source[source.key] = {label: 0 for label in TARGET_CLASSES}
        labeled_dirs = find_image_dirs(root)
        print(f"{source.key}: found {len(labeled_dirs)} mapped image folders")

        for directory, label in labeled_dirs:
            for image_path in iter_images(directory):
                if max_per_class is not None and counters[label] >= max_per_class:
                    break
                output_name = (
                    f"{source.key}_{label}_{counters[label]:06d}{image_path.suffix.lower()}"
                )
                shutil.copy2(image_path, target_dir / label / output_name)
                counters[label] += 1
                per_source[source.key][label] += 1

    metadata = {
        "target_classes": TARGET_CLASSES,
        "counts": counters,
        "sources": [
            {
                "key": source.key,
                "name": source.name,
                "kind": source.kind,
                "url": source.url,
                "kaggle_slug": source.kaggle_slug,
                "license": source.license,
                "local_path": str(root),
                "class_counts": per_source[source.key],
            }
            for source, root in source_roots
        ],
    }
    (target_dir.parent / "dataset_sources.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return counters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and merge waste datasets into data/waste_dataset."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["uci-realwaste"],
        choices=sorted(SOURCES),
        help="Dataset sources to download and merge.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data") / "raw",
        help="Raw downloaded datasets directory.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("data") / "waste_dataset",
        help="Merged ImageFolder dataset directory.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional limit after merging, useful for quick training tests.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List supported sources and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        for key, source in SOURCES.items():
            location = source.url or source.kaggle_slug
            print(f"{key:20s} {source.name} | {source.kind} | {location}")
        return

    source_roots = []
    for key in args.sources:
        source = SOURCES[key]
        print(f"Fetching {source.name} ({source.key})")
        root = fetch_source(source, args.raw_dir)
        source_roots.append((source, root))

    counts = merge_sources(source_roots, args.target, args.max_per_class)
    print(f"\nMerged dataset saved to: {args.target.resolve()}")
    for label in TARGET_CLASSES:
        print(f"{label:10s} {counts[label]:5d} images")


if __name__ == "__main__":
    main()
