from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from skimage.measure import shannon_entropy

ImageMethod = Callable[[np.ndarray], np.ndarray]


def _luminance_transform(image: np.ndarray, operation: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    transformed = operation(lightness)
    return cv2.cvtColor(cv2.merge((transformed, channel_a, channel_b)), cv2.COLOR_LAB2RGB)


def identity(image: np.ndarray) -> np.ndarray:
    return image.copy()


def clahe(image: np.ndarray) -> np.ndarray:
    enhancer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return _luminance_transform(image, enhancer.apply)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    return _luminance_transform(image, cv2.equalizeHist)


def gamma_correction(image: np.ndarray, gamma: float = 0.8) -> np.ndarray:
    table = np.array([((value / 255.0) ** gamma) * 255 for value in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def unsharp_mask(image: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(image, 1.6, blurred, -0.6, 0)


def neutrosophic_enhancement(image: np.ndarray) -> np.ndarray:
    rgb_float = image.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    local_mean = cv2.GaussianBlur(gray, (5, 5), 0)
    deviation = np.abs(gray - local_mean)

    truth = cv2.normalize(local_mean, None, 0.0, 1.0, cv2.NORM_MINMAX)
    indeterminacy = cv2.normalize(deviation, None, 0.0, 1.0, cv2.NORM_MINMAX)
    falsity = 1.0 - truth
    certainty = np.clip(1.0 - indeterminacy, 0.0, 1.0)

    enhanced_luminance = np.clip((truth * certainty) + (gray * indeterminacy) - (0.15 * falsity), 0.0, 1.0)
    scale = enhanced_luminance / np.maximum(gray, 1e-4)
    enhanced = np.clip(rgb_float * scale[..., None], 0.0, 1.0)
    enhanced = (enhanced * 255).astype(np.uint8)
    return clahe(enhanced)


ENHANCEMENT_METHODS: dict[str, ImageMethod] = {
    "original": identity,
    "clahe": clahe,
    "histogram_equalization": histogram_equalization,
    "gamma": gamma_correction,
    "unsharp_mask": unsharp_mask,
    "neutrosophic": neutrosophic_enhancement,
}


def image_quality_metrics(image: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return {
        "entropy": float(shannon_entropy(gray)),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def _balanced_sample(manifest: pd.DataFrame, split: str, sample_size: int, seed: int) -> pd.DataFrame:
    candidates = manifest.loc[manifest["split"] == split]
    per_class = max(1, sample_size // candidates["label"].nunique())
    sampled = pd.concat(
        [
            group.sample(n=min(len(group), per_class), random_state=seed)
            for _, group in candidates.groupby("label", sort=True)
        ],
        ignore_index=True,
    )
    return sampled


def benchmark_enhancements(
    manifest: pd.DataFrame,
    output_dir: str | Path,
    sample_size: int = 250,
    seed: int = 42,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sample = _balanced_sample(manifest, "validation", sample_size, seed)
    rows: list[dict[str, object]] = []

    for row in sample.itertuples(index=False):
        bgr = cv2.imread(row.path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for method_name, method in ENHANCEMENT_METHODS.items():
            rows.append({"method": method_name, "label": row.label, **image_quality_metrics(method(image))})

    detailed = pd.DataFrame(rows)
    summary = detailed.groupby("method")[["entropy", "contrast", "sharpness"]].mean()
    standardized = (summary - summary.mean()) / summary.std(ddof=0).replace(0, 1)
    summary["quality_proxy"] = standardized.mean(axis=1)
    summary = summary.sort_values("quality_proxy", ascending=False).reset_index()
    detailed.to_csv(output / "enhancement_detailed.csv", index=False)
    summary.to_csv(output / "enhancement_comparison.csv", index=False)

    chart_data = summary.melt(id_vars="method", var_name="metric", value_name="value")
    normalized = chart_data.groupby("metric")["value"].transform(
        lambda values: (values - values.min()) / max(values.max() - values.min(), 1e-12)
    )
    chart_data["normalized_value"] = normalized
    plt.figure(figsize=(12, 6))
    sns.barplot(data=chart_data, x="method", y="normalized_value", hue="metric")
    plt.title("Enhancement comparison (normalized no-reference metrics)")
    plt.xlabel("")
    plt.ylabel("Normalized score")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output / "enhancement_comparison.png", dpi=200)
    plt.close()
    return summary