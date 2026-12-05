from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import yaml
from torch.utils.data import DataLoader

from liver_cancer.data import LiverImageDataset, audit_dataset, create_stratified_splits, seed_everything
from liver_cancer.enhancement import benchmark_enhancements
from liver_cancer.features import benchmark_feature_optimization, extract_embeddings
from liver_cancer.inference import predict_image
from liver_cancer.models import BACKBONES, MultiScaleClassifier, freeze_backbone
from liver_cancer.preprocessing import ImagePreprocessor
from liver_cancer.segmentation import benchmark_segmenters
from liver_cancer.training import train_and_compare


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base = config_path.parent.parent
    for key in ("dataset_root", "output_dir"):
        candidate = Path(config[key])
        config[key] = str(candidate if candidate.is_absolute() else (base / candidate).resolve())
    return config


def _paths(config: dict[str, Any]) -> tuple[Path, Path]:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    return output, output / "splits.csv"


def _ensure_manifest(config: dict[str, Any]) -> pd.DataFrame:
    _, manifest_path = _paths(config)
    if manifest_path.exists():
        return pd.read_csv(manifest_path)
    return create_stratified_splits(
        config["dataset_root"],
        manifest_path,
        seed=config["seed"],
        validation_fraction=config["validation_fraction"],
        test_fraction=config["test_fraction"],
    )


def _loaders(config: dict[str, Any], manifest: pd.DataFrame) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    settings = config["training"]
    preprocessing = config["preprocessing"]
    common = {"manifest": manifest, "image_size": config["image_size"]}
    train_dataset = LiverImageDataset(
        **common,
        split="train",
        transform=ImagePreprocessor(**preprocessing, training=True),
    )
    validation_dataset = LiverImageDataset(
        **common,
        split="validation",
        transform=ImagePreprocessor(**preprocessing, training=False),
    )
    test_dataset = LiverImageDataset(
        **common,
        split="test",
        transform=ImagePreprocessor(**preprocessing, training=False),
    )
    loader_options = {
        "batch_size": settings["batch_size"],
        "num_workers": settings["num_workers"],
        "pin_memory": torch.cuda.is_available(),
    }
    return (
        DataLoader(train_dataset, shuffle=True, **loader_options),
        DataLoader(validation_dataset, shuffle=False, **loader_options),
        DataLoader(test_dataset, shuffle=False, **loader_options),
        train_dataset.classes,
    )


def command_audit(config: dict[str, Any], duplicates: bool = False) -> None:
    output, _ = _paths(config)
    audit = audit_dataset(config["dataset_root"], output / "dataset_audit.json", check_duplicates=duplicates)
    counts = pd.DataFrame({"class": audit.class_counts.keys(), "images": audit.class_counts.values()})
    plt.figure(figsize=(10, 5))
    sns.barplot(data=counts, x="class", y="images", hue="class", legend=False)
    plt.title(f"Dataset class distribution (n={audit.image_count:,})")
    plt.xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output / "dataset_distribution.png", dpi=200)
    plt.close()
    print(json.dumps(audit.__dict__, indent=2))


def command_split(config: dict[str, Any]) -> None:
    manifest = _ensure_manifest(config)
    print(manifest.groupby(["split", "label"]).size().unstack(fill_value=0))


def command_enhancement(config: dict[str, Any]) -> None:
    output, _ = _paths(config)
    result = benchmark_enhancements(
        _ensure_manifest(config),
        output / "enhancement",
        sample_size=config["benchmarks"]["enhancement_samples"],
        seed=config["seed"],
    )
    print(result.to_string(index=False))


def command_segmentation(config: dict[str, Any]) -> None:
    output, _ = _paths(config)
    result = benchmark_segmenters(
        _ensure_manifest(config),
        output / "segmentation",
        sample_size=config["benchmarks"]["segmentation_samples"],
        seed=config["seed"],
    )
    print(result.to_string(index=False))


def command_features(config: dict[str, Any]) -> None:
    output, _ = _paths(config)
    manifest = _ensure_manifest(config)
    train_loader, validation_loader, _, _ = _loaders(config, manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = config["benchmarks"]["feature_backbone"]
    model = MultiScaleClassifier(backbone, manifest["label"].nunique(), pretrained=True).to(device)
    freeze_backbone(model)
    train_features, train_labels = extract_embeddings(model, train_loader, device)
    validation_features, validation_labels = extract_embeddings(model, validation_loader, device)
    result = benchmark_feature_optimization(
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        output / "features",
    )
    print(result.to_string(index=False))


def command_train(config: dict[str, Any], models: list[str] | None = None) -> None:
    output, _ = _paths(config)
    train_loader, validation_loader, test_loader, class_names = _loaders(config, _ensure_manifest(config))
    settings = config["training"]
    selected_models = models or settings["models"]
    unknown = sorted(set(selected_models) - set(BACKBONES))
    if unknown:
        raise ValueError(f"Unknown models: {', '.join(unknown)}")
    result = train_and_compare(
        selected_models,
        train_loader,
        validation_loader,
        test_loader,
        class_names,
        output / "classification",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        epochs=settings["epochs"],
        learning_rate=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        patience=settings["patience"],
        pretrained=settings["pretrained"],
    )
    print(result.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-stage liver MRI classification experiments")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML experiment configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Audit image counts, dimensions, readability, and optionally duplicates")
    audit.add_argument("--duplicates", action="store_true", help="Compute SHA-256 duplicate groups (slower)")
    commands.add_parser("split", help="Create deterministic stratified train/validation/test manifests")
    commands.add_parser("benchmark-enhancement", help="Compare six image enhancement methods")
    commands.add_parser("benchmark-segmentation", help="Compare six unsupervised segmentation methods")
    commands.add_parser("benchmark-features", help="Compare six feature optimization methods")
    train = commands.add_parser("train", help="Train and compare deep-learning classifiers")
    train.add_argument("--models", nargs="+", choices=list(BACKBONES), help="Subset of configured models")
    commands.add_parser("run-all", help="Run audit, splits, all benchmarks, and classification")
    inference = commands.add_parser("predict", help="Classify one image using a saved checkpoint")
    inference.add_argument("--image", required=True)
    inference.add_argument("--checkpoint", required=True)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = load_config(arguments.config)
    seed_everything(config["seed"])
    if arguments.command == "audit":
        command_audit(config, arguments.duplicates)
    elif arguments.command == "split":
        command_split(config)
    elif arguments.command == "benchmark-enhancement":
        command_enhancement(config)
    elif arguments.command == "benchmark-segmentation":
        command_segmentation(config)
    elif arguments.command == "benchmark-features":
        command_features(config)
    elif arguments.command == "train":
        command_train(config, arguments.models)
    elif arguments.command == "run-all":
        command_audit(config)
        command_split(config)
        command_enhancement(config)
        command_segmentation(config)
        command_features(config)
        command_train(config)
    elif arguments.command == "predict":
        result = predict_image(
            arguments.image,
            arguments.checkpoint,
            image_size=config["image_size"],
            **config["preprocessing"],
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()