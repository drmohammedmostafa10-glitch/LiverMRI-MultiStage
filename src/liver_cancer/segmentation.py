from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

SegmentationMethod = Callable[[np.ndarray], np.ndarray]
MAX_FIT_PIXELS = 4096


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _fit_sample(pixels: np.ndarray) -> np.ndarray:
    if len(pixels) <= MAX_FIT_PIXELS:
        return pixels
    indices = np.linspace(0, len(pixels) - 1, MAX_FIT_PIXELS, dtype=int)
    return pixels[indices]


def _clean(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    return (labels == keep).astype(np.uint8) * 255


def otsu(image: np.ndarray) -> np.ndarray:
    _, mask = cv2.threshold(_gray(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _clean(mask)


def adaptive_threshold(image: np.ndarray) -> np.ndarray:
    mask = cv2.adaptiveThreshold(
        _gray(image), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -2
    )
    return _clean(mask)


def kmeans(image: np.ndarray) -> np.ndarray:
    gray = _gray(image)
    pixels = gray.reshape(-1, 1).astype(np.float32)
    model = KMeans(n_clusters=3, n_init=5, random_state=42)
    model.fit(_fit_sample(pixels))
    labels = model.predict(pixels)
    centers = model.cluster_centers_.ravel()
    mask = (labels.reshape(gray.shape) == int(np.argmax(centers))).astype(np.uint8) * 255
    return _clean(mask)


def gaussian_mixture(image: np.ndarray) -> np.ndarray:
    gray = _gray(image)
    pixels = gray.reshape(-1, 1).astype(np.float32)
    model = GaussianMixture(n_components=3, covariance_type="full", random_state=42, max_iter=100)
    model.fit(_fit_sample(pixels))
    labels = model.predict(pixels)
    foreground = int(np.argmax(model.means_.ravel()))
    return _clean((labels.reshape(gray.shape) == foreground).astype(np.uint8) * 255)


def fuzzy_cmeans(image: np.ndarray, clusters: int = 3, iterations: int = 30, fuzziness: float = 2.0) -> np.ndarray:
    gray = _gray(image)
    pixels = gray.reshape(-1).astype(np.float32) / 255.0
    fit_pixels = _fit_sample(pixels)
    centers = np.quantile(fit_pixels, np.linspace(0.2, 0.8, clusters))
    membership = np.zeros((len(fit_pixels), clusters), dtype=np.float32)

    for _ in range(iterations):
        distances = np.maximum(np.abs(fit_pixels[:, None] - centers[None, :]), 1e-6)
        ratios = (distances[:, :, None] / distances[:, None, :]) ** (2.0 / (fuzziness - 1.0))
        membership = 1.0 / ratios.sum(axis=2)
        weights = membership**fuzziness
        updated = (weights * fit_pixels[:, None]).sum(axis=0) / np.maximum(weights.sum(axis=0), 1e-6)
        if np.allclose(centers, updated, atol=1e-4):
            break
        centers = updated

    labels = np.abs(pixels[:, None] - centers[None, :]).argmin(axis=1).reshape(gray.shape)
    return _clean((labels == int(np.argmax(centers))).astype(np.uint8) * 255)


def watershed(image: np.ndarray) -> np.ndarray:
    gray = _gray(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    low, high = np.quantile(blurred, [0.45, 0.8])
    markers = np.zeros(gray.shape, dtype=np.int32)
    markers[blurred <= low] = 1
    markers[blurred >= high] = 2
    markers = cv2.watershed(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), markers)
    return _clean((markers == 2).astype(np.uint8) * 255)


SEGMENTATION_METHODS: dict[str, SegmentationMethod] = {
    "otsu": otsu,
    "adaptive_threshold": adaptive_threshold,
    "kmeans": kmeans,
    "gaussian_mixture": gaussian_mixture,
    "fuzzy_cmeans": fuzzy_cmeans,
    "watershed": watershed,
}


def segmentation_proxy_metrics(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    gray = _gray(image).astype(np.float32)
    foreground = mask > 0
    area_fraction = float(foreground.mean())
    if foreground.all() or not foreground.any():
        return {"contrast": 0.0, "compactness": 0.0, "area_plausibility": 0.0, "proxy_score": 0.0}

    intensity_contrast = abs(float(gray[foreground].mean() - gray[~foreground].mean())) / 255.0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    area = max(float(foreground.sum()), 1.0)
    compactness = float(np.clip((4.0 * np.pi * area) / max(perimeter**2, 1.0), 0.0, 1.0))
    area_plausibility = float(np.exp(-((area_fraction - 0.2) ** 2) / (2 * 0.18**2)))
    proxy_score = (0.5 * intensity_contrast) + (0.25 * compactness) + (0.25 * area_plausibility)
    return {
        "contrast": intensity_contrast,
        "compactness": compactness,
        "area_plausibility": area_plausibility,
        "proxy_score": proxy_score,
    }


def benchmark_segmenters(
    manifest: pd.DataFrame,
    output_dir: str | Path,
    sample_size: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    candidates = manifest.loc[(manifest["split"] == "validation") & (manifest["label"] != "Healthy")]
    sample = candidates.sample(n=min(sample_size, len(candidates)), random_state=seed)
    rows: list[dict[str, object]] = []

    for row in sample.itertuples(index=False):
        bgr = cv2.imread(row.path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        image = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
        for method_name, method in SEGMENTATION_METHODS.items():
            mask = method(image)
            rows.append({"method": method_name, "label": row.label, **segmentation_proxy_metrics(image, mask)})

    detailed = pd.DataFrame(rows)
    summary = (
        detailed.groupby("method")[["contrast", "compactness", "area_plausibility", "proxy_score"]]
        .mean()
        .sort_values("proxy_score", ascending=False)
        .reset_index()
    )
    detailed.to_csv(output / "segmentation_detailed.csv", index=False)
    summary.to_csv(output / "segmentation_comparison.csv", index=False)

    plt.figure(figsize=(11, 6))
    sns.barplot(data=summary, x="method", y="proxy_score", hue="method", legend=False)
    plt.title("Unsupervised segmentation comparison (proxy score, no ground-truth masks)")
    plt.xlabel("")
    plt.ylabel("Proxy score")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output / "segmentation_comparison.png", dpi=200)
    plt.close()
    return summary