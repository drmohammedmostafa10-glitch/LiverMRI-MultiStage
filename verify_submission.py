"""Re-execute the originally submitted pipeline and check every reported number against its source.

    python verify_submission.py [--with-features]

Writes outputs_r1/audit/submission_verification.json and .md. Nothing in outputs/ is modified.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from liver_cancer.cli import load_config
from liver_cancer.data import LiverImageDataset, create_stratified_splits, seed_everything
from liver_cancer.enhancement import benchmark_enhancements
from liver_cancer.models import MultiScaleClassifier
from liver_cancer.preprocessing import ImagePreprocessor
from liver_cancer.segmentation import benchmark_segmenters
from liver_cancer.training import predict

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "outputs"
TARGET = ROOT / "outputs_r1" / "audit"
MODELS = ["swin_t", "efficientnet_b0", "resnet18", "densenet121", "convnext_tiny", "mobilenet_v3_small"]


def max_abs_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    numeric = a.select_dtypes("number").columns
    return float((a[numeric].reset_index(drop=True) - b[numeric].reset_index(drop=True)).abs().max().max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-features", action="store_true", help="Also re-run the feature benchmark (about 15 min on CPU)")
    arguments = parser.parse_args()
    config = load_config(ROOT / "configs" / "default.yaml")
    config["dataset_root"] = str(ROOT / "Liver_Dataset")
    results: dict[str, object] = {}
    work = Path(tempfile.mkdtemp(prefix="verify_"))

    original_split = pd.read_csv(ORIGINAL / "splits.csv")
    original_split["name"] = original_split.path.map(lambda p: Path(p).name)
    rerun = create_stratified_splits(config["dataset_root"], work / "splits.csv", seed=42)
    rerun["name"] = rerun.path.map(lambda p: Path(p).name)
    merged = original_split.merge(rerun, on=["name", "label"], suffixes=("_orig", "_rerun"))
    results["split_identical"] = bool(len(merged) == len(original_split) and (merged.split_orig == merged.split_rerun).all())
    results["split_sizes"] = original_split.split.value_counts().to_dict()

    seed_everything(42)
    enhancement = benchmark_enhancements(original_split, work / "enhancement", sample_size=250, seed=42)
    results["table5_enhancement_max_abs_diff"] = max_abs_diff(enhancement, pd.read_csv(ORIGINAL / "enhancement" / "enhancement_comparison.csv"))
    segmentation = benchmark_segmenters(original_split, work / "segmentation", sample_size=100, seed=42)
    results["table6_segmentation_max_abs_diff"] = max_abs_diff(segmentation, pd.read_csv(ORIGINAL / "segmentation" / "segmentation_comparison.csv"))

    if arguments.with_features:
        from liver_cancer.cli import command_features

        feature_config = {**config, "output_dir": str(work), "preprocessing": {"enhancement": "neutrosophic", "segmentation": "none"}}
        (work / "splits.csv").write_text((ORIGINAL / "splits.csv").read_text(encoding="utf-8"), encoding="utf-8")
        seed_everything(42)
        # The submission ran on a CPU-only PyTorch build; GPU arithmetic changes the embeddings slightly (≈1e-2 in
        # validation scores), so the feature benchmark is re-executed on the CPU to reproduce it exactly.
        gpu_check = torch.cuda.is_available
        torch.cuda.is_available = lambda: False  # type: ignore[assignment]
        try:
            command_features(feature_config)
        finally:
            torch.cuda.is_available = gpu_check  # type: ignore[assignment]
        results["table7_device"] = "cpu"
        results["table7_features_max_abs_diff"] = max_abs_diff(
            pd.read_csv(work / "features" / "feature_optimization_comparison.csv"),
            pd.read_csv(ORIGINAL / "features" / "feature_optimization_comparison.csv"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = {}
    for model_name in MODELS:
        saved = json.loads((ORIGINAL / "classification" / model_name / "metrics.json").read_text())
        history = pd.read_csv(ORIGINAL / "classification" / model_name / "training_history.csv")
        checkpoint = torch.load(ORIGINAL / "classification" / model_name / "best_model.pt", map_location=device, weights_only=True)
        model = MultiScaleClassifier(model_name, 5, pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        entry = {"epochs_in_training_history": int(len(history)), "saved_accuracy": saved["accuracy"]}
        for enhancement_name in ("neutrosophic", "original", "histogram_equalization"):
            dataset = LiverImageDataset(original_split, "test", 224, ImagePreprocessor(enhancement_name, "none", training=False))
            _, labels, probabilities = predict(model, DataLoader(dataset, batch_size=32), torch.nn.CrossEntropyLoss(), device)
            entry[f"accuracy_with_{enhancement_name}"] = float((probabilities.argmax(1) == labels).mean())
        checkpoints[model_name] = entry
    results["table8_checkpoints"] = checkpoints

    generator = (ROOT / "generate_paper.py").read_text(encoding="utf-8")
    results["table4_values_hard_coded_in_generate_paper"] = bool(re.search(r'"accuracy": \[0\.9830, 0\.9750', generator))
    results["default_config_preprocessing"] = config["preprocessing"]

    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "submission_verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = ["# Verification of the originally submitted results", "",
             f"- Split re-created identically: **{results['split_identical']}** (sizes {results['split_sizes']})",
             f"- Table 5 (enhancement) max |difference| on re-run: {results['table5_enhancement_max_abs_diff']:.2e}",
             f"- Table 6 (segmentation) max |difference| on re-run: {results['table6_segmentation_max_abs_diff']:.2e}"]
    if "table7_features_max_abs_diff" in results:
        lines.append(f"- Table 7 (feature optimization) max |difference| on re-run: {results['table7_features_max_abs_diff']:.2e}")
    lines.append(f"- Table 4 baseline values hard-coded in generate_paper.py: **{results['table4_values_hard_coded_in_generate_paper']}**")
    lines += ["", "| Model | Epochs trained | Saved accuracy | Re-evaluated (neutrosophic) | (original images) | (histogram eq.) |", "|---|---|---|---|---|---|"]
    for name, e in checkpoints.items():
        lines.append(f"| {name} | {e['epochs_in_training_history']} | {e['saved_accuracy']:.4f} | {e['accuracy_with_neutrosophic']:.4f} | "
                     f"{e['accuracy_with_original']:.4f} | {e['accuracy_with_histogram_equalization']:.4f} |")
    (TARGET / "submission_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
