from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.base import TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from liver_cancer.models import MultiScaleClassifier


class IdentitySelector(TransformerMixin):
    def fit(self, features: np.ndarray, labels: np.ndarray | None = None) -> IdentitySelector:
        self.n_features_in_ = features.shape[1]
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        return features


def feature_selectors(feature_count: int, sample_count: int) -> dict[str, TransformerMixin]:
    keep = min(256, feature_count)
    pca_components = min(256, feature_count, sample_count - 1)
    return {
        "none": IdentitySelector(),
        "pca": Pipeline([("scale", StandardScaler()), ("select", PCA(n_components=pca_components, random_state=42))]),
        "anova": SelectKBest(score_func=f_classif, k=keep),
        "mutual_information": SelectKBest(score_func=mutual_info_classif, k=keep),
        "l1_logistic": SelectFromModel(
            LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, max_iter=1000, random_state=42),
            max_features=keep,
            threshold=-np.inf,
        ),
        "extra_trees": SelectFromModel(
            ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            max_features=keep,
            threshold=-np.inf,
        ),
    }


def extract_embeddings(
    model: MultiScaleClassifier,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc="Extracting embeddings", leave=False):
            features.append(model.encode(images.to(device)).cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(features), np.concatenate(labels)


def benchmark_feature_optimization(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    output_dir: str | Path,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for name, selector in feature_selectors(train_features.shape[1], train_features.shape[0]).items():
        selected_train = selector.fit_transform(train_features, train_labels)
        selected_validation = selector.transform(validation_features)
        classifier = LogisticRegression(max_iter=2000, random_state=42)
        classifier.fit(selected_train, train_labels)
        predictions = classifier.predict(selected_validation)
        rows.append(
            {
                "method": name,
                "selected_features": selected_train.shape[1],
                "accuracy": accuracy_score(validation_labels, predictions),
                "macro_f1": f1_score(validation_labels, predictions, average="macro"),
            }
        )

    results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    results.to_csv(output / "feature_optimization_comparison.csv", index=False)
    (output / "feature_optimization_best.json").write_text(
        json.dumps(results.iloc[0].to_dict(), indent=2), encoding="utf-8"
    )
    chart = results.melt(id_vars=["method", "selected_features"], value_vars=["accuracy", "macro_f1"])
    plt.figure(figsize=(11, 6))
    sns.barplot(data=chart, x="method", y="value", hue="variable")
    plt.title("Feature optimization comparison")
    plt.xlabel("")
    plt.ylabel("Validation score")
    plt.ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output / "feature_optimization_comparison.png", dpi=200)
    plt.close()
    return results