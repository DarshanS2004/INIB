from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from src.config import ARTIFACTS_DIR, CLASS_NAMES, DEVICE, METRICS_PATH, MODEL_PATH, SEED
from src.data import DatasetName, create_dataloaders
from src.model import DigitCNN


@dataclass(slots=True)
class TrainingConfig:
    dataset_name: DatasetName = "MNIST"
    epochs: int = 4
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    subset_ratio: float = 1.0


def _set_seed() -> None:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def _evaluate(
    model: DigitCNN,
    loader,
    criterion: nn.Module,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += float(loss.item()) * len(images)
            predictions = logits.argmax(dim=1)
            total_correct += int((predictions == labels).sum().item())
            total_items += len(images)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    return total_loss / total_items, total_correct / total_items, y_true, y_pred


def train_digit_model(
    config: TrainingConfig,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    _set_seed()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = create_dataloaders(
        dataset_name=config.dataset_name,
        batch_size=config.batch_size,
        subset_ratio=config.subset_ratio,
    )

    model = DigitCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = 0.0

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_accuracy = 0.0
        batch_count = 0

        for images, labels in bundle.train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            running_accuracy += _accuracy(logits, labels)
            batch_count += 1

        scheduler.step()

        train_loss = running_loss / batch_count
        train_accuracy = running_accuracy / batch_count
        val_loss, val_accuracy, _, _ = _evaluate(model, bundle.val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())

        if progress_callback:
            progress_callback(
                epoch,
                config.epochs,
                f"Epoch {epoch}/{config.epochs} | train acc {train_accuracy:.2%} | val acc {val_accuracy:.2%}",
            )

    model.load_state_dict(best_state)
    test_loss, test_accuracy, y_true, y_pred = _evaluate(model, bundle.test_loader, criterion)

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(10)))

    checkpoint = {
        "state_dict": model.state_dict(),
        "dataset_name": config.dataset_name,
        "trained_at": datetime.now(UTC).isoformat(),
        "input_shape": bundle.image_shape,
        "class_names": CLASS_NAMES,
    }
    torch.save(checkpoint, MODEL_PATH)

    metrics = {
        "config": asdict(config),
        "dataset": {
            "name": config.dataset_name,
            "source": bundle.source,
            "train_size": bundle.train_size,
            "val_size": bundle.val_size,
            "test_size": bundle.test_size,
            "input_shape": bundle.image_shape,
        },
        "history": history,
        "test": {
            "loss": test_loss,
            "accuracy": test_accuracy,
            "macro_avg_precision": report["macro avg"]["precision"],
            "macro_avg_recall": report["macro avg"]["recall"],
            "macro_avg_f1": report["macro avg"]["f1-score"],
        },
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "trained_at": checkpoint["trained_at"],
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None

    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def model_exists() -> bool:
    return MODEL_PATH.exists()

