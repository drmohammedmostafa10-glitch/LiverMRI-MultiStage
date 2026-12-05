from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from liver_cancer.models import MultiScaleClassifier


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * len(labels)
    return running_loss / len(loader.dataset)


def predict(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    labels_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            running_loss += criterion(logits, labels).item() * len(labels)
            labels_all.append(labels.cpu().numpy())
            probabilities_all.append(torch.softmax(logits, dim=1).cpu().numpy())
    return running_loss / len(loader.dataset), np.concatenate(labels_all), np.concatenate(probabilities_all)


def train_model(
    model: MultiScaleClassifier,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
) -> tuple[MultiScaleClassifier, pd.DataFrame]:
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.3)
    best_state = deepcopy(model.state_dict())
    best_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(model, train_loader, criterion, optimizer, device)
        validation_loss, labels, probabilities = predict(model, validation_loader, criterion, device)
        validation_f1 = f1_score(labels, probabilities.argmax(axis=1), average="macro")
        scheduler.step(validation_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_macro_f1": validation_f1,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def evaluate_model(
    model: MultiScaleClassifier,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    output_dir: str | Path,
) -> dict[str, float]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    criterion = nn.CrossEntropyLoss()
    loss, labels, probabilities = predict(model, loader, criterion, device)
    predictions = probabilities.argmax(axis=1)
    metrics = {
        "loss": loss,
        "accuracy": accuracy_score(labels, predictions),
        "precision_macro": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
        "auc_macro_ovr": roc_auc_score(labels, probabilities, average="macro", multi_class="ovr"),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = classification_report(labels, predictions, target_names=class_names, output_dict=True, zero_division=0)
    (output / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    matrix = confusion_matrix(labels, predictions)
    plt.figure(figsize=(9, 7))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Test confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=200)
    plt.close()

    binary_labels = label_binarize(labels, classes=np.arange(len(class_names)))
    plt.figure(figsize=(9, 7))
    for class_index, class_name in enumerate(class_names):
        false_positive_rate, true_positive_rate, _ = roc_curve(binary_labels[:, class_index], probabilities[:, class_index])
        class_auc = auc(false_positive_rate, true_positive_rate)
        plt.plot(false_positive_rate, true_positive_rate, label=f"{class_name} (AUC={class_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.title("One-vs-rest ROC curves")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output / "roc_curves.png", dpi=200)
    plt.close()
    return metrics


def plot_training_history(history: pd.DataFrame, output_path: str | Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train")
    axes[0].plot(history["epoch"], history["validation_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["validation_macro_f1"], color="#00876c")
    axes[1].set(title="Validation macro F1", xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def train_and_compare(
    backbone_names: list[str],
    train_loader: DataLoader,
    validation_loader: DataLoader,
    test_loader: DataLoader,
    class_names: list[str],
    output_dir: str | Path,
    device: torch.device,
    epochs: int = 25,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
    pretrained: bool = True,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for backbone_name in backbone_names:
        started = time.perf_counter()
        model_output = output / backbone_name
        model_output.mkdir(parents=True, exist_ok=True)
        model = MultiScaleClassifier(backbone_name, len(class_names), pretrained=pretrained)
        model, history = train_model(
            model,
            train_loader,
            validation_loader,
            device,
            epochs,
            learning_rate,
            weight_decay,
            patience,
        )
        history.to_csv(model_output / "training_history.csv", index=False)
        plot_training_history(history, model_output / "training_history.png")
        torch.save(
            {"state_dict": model.state_dict(), "backbone": backbone_name, "class_names": class_names},
            model_output / "best_model.pt",
        )
        metrics = evaluate_model(model, test_loader, class_names, device, model_output)
        rows.append({"model": backbone_name, **metrics, "training_seconds": time.perf_counter() - started})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparison = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    comparison.to_csv(output / "classification_comparison.csv", index=False)
    chart = comparison.melt(
        id_vars="model",
        value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro_ovr"],
        var_name="metric",
        value_name="score",
    )
    plt.figure(figsize=(13, 7))
    sns.barplot(data=chart, x="model", y="score", hue="metric")
    plt.title("Deep-learning model comparison on the held-out test set")
    plt.xlabel("")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output / "classification_comparison.png", dpi=200)
    plt.close()
    return comparison