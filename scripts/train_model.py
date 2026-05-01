from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(architecture: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    architecture = architecture.lower()
    try:
        if architecture == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v2(weights=weights)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
            return model
        if architecture == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            return model
        if architecture == "vgg16":
            weights = models.VGG16_Weights.DEFAULT if pretrained else None
            model = models.vgg16(weights=weights)
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
            return model
    except Exception as exc:
        print(f"Pretrained weights unavailable: {exc}")
        print("Falling back to random initialization.")
        return build_model(architecture, num_classes, pretrained=False)
    raise ValueError(f"Unsupported architecture: {architecture}")


def freeze_backbone(model: nn.Module, architecture: str) -> None:
    for param in model.parameters():
        param.requires_grad = False
    architecture = architecture.lower()
    if architecture == "mobilenet_v2":
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif architecture == "resnet18":
        for param in model.fc.parameters():
            param.requires_grad = True
    elif architecture == "vgg16":
        for param in model.classifier[6].parameters():
            param.requires_grad = True


def build_indices(dataset: datasets.ImageFolder, max_per_class: int | None) -> tuple[list[int], list[int]]:
    by_class: dict[int, list[int]] = {idx: [] for idx in range(len(dataset.classes))}
    for index, (_, label) in enumerate(dataset.samples):
        by_class[label].append(index)

    selected: list[int] = []
    selected_labels: list[int] = []
    for label, indices in by_class.items():
        random.shuffle(indices)
        limited = indices[:max_per_class] if max_per_class else indices
        selected.extend(limited)
        selected_labels.extend([label] * len(limited))

    return selected, selected_labels


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return total_loss / total, total_correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    return {
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "classification_report": classification_report(
            all_labels,
            all_preds,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train waste classifier checkpoint.")
    parser.add_argument("--data-dir", type=Path, default=Path("data") / "waste_dataset")
    parser.add_argument("--model-out", type=Path, default=Path("models") / "waste_classifier.pth")
    parser.add_argument("--metrics-out", type=Path, default=Path("models") / "training_metrics.json")
    parser.add_argument("--architecture", default="mobilenet_v2", choices=["mobilenet_v2", "resnet18", "vgg16"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze", action="store_true", help="Train all model layers instead of only the classifier head.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    if not args.data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {args.data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    base_dataset = datasets.ImageFolder(args.data_dir)
    selected_indices, selected_labels = build_indices(base_dataset, args.max_per_class)
    train_indices, val_indices = train_test_split(
        selected_indices,
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=selected_labels,
    )

    train_dataset = datasets.ImageFolder(args.data_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(args.data_dir, transform=val_transform)
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    class_names = base_dataset.classes
    print(f"Classes: {class_names}")
    print(f"Train images: {len(train_subset)} | Validation images: {len(val_subset)}")

    model = build_model(args.architecture, len(class_names), pretrained=not args.no_pretrained)
    if not args.unfreeze:
        freeze_backbone(model, args.architecture)
        print("Training classifier head only. Use --unfreeze for full fine-tuning.")
    model.to(device)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = evaluate(model, val_loader, class_names, device)
    metrics["history"] = history
    metrics["best_val_acc"] = best_acc
    metrics["class_names"] = class_names
    metrics["architecture"] = args.architecture
    metrics["image_size"] = args.image_size
    metrics["train_images"] = len(train_subset)
    metrics["val_images"] = len(val_subset)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": args.architecture,
            "class_names": class_names,
            "image_size": args.image_size,
            "model_state_dict": model.state_dict(),
            "best_val_acc": best_acc,
            "history": history,
        },
        args.model_out,
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved model: {args.model_out.resolve()}")
    print(f"Saved metrics: {args.metrics_out.resolve()}")
    print(f"Best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
