"""Revision-1 experiment protocol.

Adds what the original pipeline lacked, without changing the original modules:

* a duplicate audit (byte-identical copies and near-duplicate families, including flips),
* a leakage-controlled split (exact copies removed, near-duplicate families kept in one partition),
* cached deterministic preprocessing (enhancement -> segmentation mask), identical to ImagePreprocessor,
* a stage-wise ablation: A0 baseline, A1 +enhancement, A2 +segmentation, A3 +feature optimisation,
* per-image test predictions and cluster-bootstrap 95% confidence intervals.

Method choices for A1-A3 are taken from the rank-1 method of each validation benchmark, so no test data
influences any choice.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from copy import deepcopy
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from torch import nn
from torch.utils.data import DataLoader, Dataset

from liver_cancer.data import discover_images, seed_everything
from liver_cancer.enhancement import ENHANCEMENT_METHODS, image_quality_metrics
from liver_cancer.features import feature_selectors
from liver_cancer.models import MultiScaleClassifier, freeze_backbone
from liver_cancer.preprocessing import ImagePreprocessor
from liver_cancer.segmentation import SEGMENTATION_METHODS, segmentation_proxy_metrics
from liver_cancer.training import predict, train_model

METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro_ovr"]


# --------------------------------------------------------------------------- environment
def _cpu_name() -> str:
    """Marketing name of the CPU (Windows registry, /proc/cpuinfo), falling back to platform.processor()."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:  # noqa: BLE001 - not Windows
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor()


def environment_report() -> dict[str, str]:
    import sklearn
    import torchvision

    report = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": _cpu_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "opencv": cv2.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "seaborn": sns.__version__,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = props.name
        report["gpu_memory_gb"] = f"{props.total_memory / 1024**3:.1f}"
        report["cuda_runtime"] = str(torch.version.cuda)
    try:
        import ctypes

        class _Mem(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

        memory = _Mem()
        memory.dwLength = ctypes.sizeof(_Mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))  # type: ignore[attr-defined]
        report["ram_gb"] = f"{memory.ullTotalPhys / 1024**3:.1f}"
    except Exception:  # noqa: BLE001 - informational only
        pass
    return report


# --------------------------------------------------------------------------- duplicate audit
def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _thumbnails(paths: list[str], size: int = 32) -> np.ndarray:
    return np.stack(
        [
            cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
            for p in paths
        ]
    )


def _zscore_rows(array: np.ndarray) -> np.ndarray:
    flat = array.reshape(len(array), -1).astype(np.float32)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)


def flip_invariant_similarity(paths: list[str], size: int = 32) -> np.ndarray:
    """Maximum Pearson correlation between 32x32 thumbnails over the four flip variants."""
    thumbs = _thumbnails(paths, size)
    base = _zscore_rows(thumbs)
    best = np.full((len(base), len(base)), -1.0, dtype=np.float32)
    for variant in (thumbs, thumbs[:, :, ::-1], thumbs[:, ::-1, :], thumbs[:, ::-1, ::-1]):
        best = np.maximum(best, base @ _zscore_rows(variant).T)
    return best


def audit_duplicates(dataset_root: str | Path, output_dir: str | Path, threshold: float = 0.97) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = discover_images(dataset_root)
    frame["name"] = frame["path"].map(lambda p: Path(p).name)
    frame["sha256"] = Parallel(n_jobs=8)(delayed(_sha256)(p) for p in frame["path"])
    frame["unique_id"] = pd.factorize(frame["sha256"])[0]
    representatives = frame.drop_duplicates("sha256").reset_index(drop=True)
    similarity = flip_invariant_similarity(representatives["path"].tolist())
    _, family = connected_components(csr_matrix(similarity > threshold), directed=False)
    representatives["family"] = family
    frame = frame.merge(representatives[["sha256", "family"]], on="sha256", how="left")
    frame["is_representative"] = ~frame.duplicated("sha256")

    family_labels = representatives.groupby("family")["label"].nunique()
    mixed_families = set(family_labels[family_labels > 1].index)
    sha_labels = frame.groupby("sha256")["label"].nunique()
    per_class = []
    for label, group in frame.groupby("label"):
        reps = group[group["is_representative"]]
        per_class.append(
            {
                "class": label,
                "files": len(group),
                "unique_images": int(group["sha256"].nunique()),
                "exact_copies_removed": int(len(group) - group["sha256"].nunique()),
                "near_duplicate_families": int(reps["family"].nunique()),
                "unique_images_in_mixed_label_families": int(reps["family"].isin(mixed_families).sum()),
            }
        )
    per_class_frame = pd.DataFrame(per_class)
    total = per_class_frame.drop(columns="class").sum()
    total["near_duplicate_families"] = int(representatives["family"].nunique())
    per_class_frame = pd.concat([per_class_frame, pd.DataFrame([{"class": "Total", **total.to_dict()}])], ignore_index=True)
    summary = {
        "files": len(frame),
        "unique_images": int(frame["sha256"].nunique()),
        "copies_per_unique_image": {str(k): int(v) for k, v in frame.groupby("sha256").size().value_counts().sort_index().items()},
        "exact_duplicates_across_classes": int((sha_labels > 1).sum()),
        "similarity": "max Pearson correlation of 32x32 grayscale thumbnails over 4 flip variants",
        "family_threshold": threshold,
        "near_duplicate_families": int(representatives["family"].nunique()),
        "mixed_label_families": len(mixed_families),
        "unique_images_in_mixed_label_families": int(representatives["family"].isin(mixed_families).sum()),
    }
    frame.to_csv(output / "image_audit.csv", index=False)
    per_class_frame.to_csv(output / "duplicate_audit_by_class.csv", index=False)
    (output / "duplicate_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return frame


def leakage_report(audit: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, float]:
    """How many evaluation images have an exact copy / a near-duplicate family member in training."""
    merged = manifest
    if not {"sha256", "family"} <= set(manifest.columns):
        merged = manifest.merge(audit[["name", "label", "sha256", "family"]], on=["name", "label"], how="left")
    train = merged[merged["split"] == "train"]
    report: dict[str, float] = {}
    for split in ("validation", "test"):
        part = merged[merged["split"] == split]
        report[f"{split}_images"] = len(part)
        report[f"{split}_with_exact_copy_in_train"] = float(part["sha256"].isin(set(train["sha256"])).mean())
        report[f"{split}_with_family_member_in_train"] = float(part["family"].isin(set(train["family"])).mean())
    return report


# --------------------------------------------------------------------------- splits
def image_level_manifest(manifest: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    result = manifest.copy()
    result["name"] = result["path"].map(lambda p: Path(p).name)
    return result.merge(audit[["name", "label", "sha256", "family"]], on=["name", "label"], how="left")


def create_grouped_split(
    audit: pd.DataFrame, seed: int = 42, validation_fraction: float = 0.15, test_fraction: float = 0.15
) -> pd.DataFrame:
    """Exact copies removed; every near-duplicate family is assigned to exactly one partition."""
    reps = audit[audit["is_representative"]].reset_index(drop=True).copy()
    test_folds = max(2, round(1 / test_fraction))
    outer = StratifiedGroupKFold(n_splits=test_folds, shuffle=True, random_state=seed)
    development_index, test_index = next(outer.split(reps, reps["label"], reps["family"]))
    development = reps.iloc[development_index]
    relative_validation = validation_fraction / (1 - len(test_index) / len(reps))
    inner = StratifiedGroupKFold(n_splits=max(2, round(1 / relative_validation)), shuffle=True, random_state=seed)
    train_index, validation_index = next(inner.split(development, development["label"], development["family"]))
    reps["split"] = "test"
    reps.loc[development.index[train_index], "split"] = "train"
    reps.loc[development.index[validation_index], "split"] = "validation"
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not set(reps.loc[reps.split == a, "family"]) & set(reps.loc[reps.split == b, "family"]), (a, b)
    return reps[["path", "label", "split", "name", "sha256", "family"]].sort_values(["split", "label", "path"])


# --------------------------------------------------------------------------- shortcut controls
def body_mask(image: np.ndarray) -> np.ndarray:
    """Binary mask of the patient's body (largest bright component, holes filled)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        mask = ((labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))) * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _body_only(image: np.ndarray) -> np.ndarray:
    """Background set to exactly zero: removes background noise/processing cues, keeps all anatomy."""
    return cv2.bitwise_and(image, image, mask=body_mask(image))


def _corners_only(image: np.ndarray, size: int = 32) -> np.ndarray:
    """Only the four background corners are kept: no anatomy, no body outline."""
    output = np.zeros_like(image)
    for rows in (slice(0, size), slice(-size, None)):
        for cols in (slice(0, size), slice(-size, None)):
            output[rows, cols] = image[rows, cols]
    return output


CONTROLS = {"control-body_only": _body_only, "control-corners_only": _corners_only}


def _background_features(path: str) -> list[float]:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    corners = [gray[:24, :24], gray[:24, -24:], gray[-24:, :24], gray[-24:, -24:]]
    values = np.concatenate([c.ravel() for c in corners])
    return [values.mean(), values.std(), values.max(), float((values > 0).mean()),
            float(np.mean([cv2.Laplacian(c, cv2.CV_32F).std() for c in corners]))]


def non_deep_baselines(manifest: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Learning-free and anatomy-free reference classifiers. High accuracy here signals shortcut cues."""
    from sklearn.ensemble import RandomForestClassifier

    frame = manifest.reset_index(drop=True)
    train = np.flatnonzero(frame["split"] == "train")
    test = np.flatnonzero(frame["split"] == "test")
    labels = frame["label"].to_numpy()
    rows = []
    similarity = flip_invariant_similarity(frame["path"].tolist())
    nearest = train[similarity[np.ix_(test, train)].argmax(axis=1)]
    rows.append(("1-nearest neighbour on 32×32 thumbnails (no learning)", labels[nearest]))
    background = np.array([_background_features(p) for p in frame["path"]])
    forest = RandomForestClassifier(n_estimators=300, random_state=seed).fit(background[train], labels[train])
    rows.append(("Random forest on background-corner statistics only (no anatomy)", forest.predict(background[test])))
    sizes = np.array([[Path(p).stat().st_size] for p in frame["path"]], dtype=float)
    forest = RandomForestClassifier(n_estimators=300, random_state=seed).fit(sizes[train], labels[train])
    rows.append(("Random forest on JPEG file size only", forest.predict(sizes[test])))
    return pd.DataFrame(
        [{"reference classifier": name, "test accuracy": accuracy_score(labels[test], prediction),
          "test macro F1": f1_score(labels[test], prediction, average="macro"), "test images": len(test)}
         for name, prediction in rows]
    )


# --------------------------------------------------------------------------- cached preprocessing
def preprocess_image(path: str, enhancement: str, segmentation: str, image_size: int) -> np.ndarray:
    """Exactly the deterministic part of LiverImageDataset + ImagePreprocessor (before augmentation)."""
    image = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    image = ENHANCEMENT_METHODS[enhancement](image)
    if segmentation in CONTROLS:
        return CONTROLS[segmentation](image)
    if segmentation != "none":
        mask = SEGMENTATION_METHODS[segmentation](image)
        image = cv2.bitwise_and(image, image, mask=mask)
    return image


def _process_chunk(paths: list[str], start: int, destination: str, enhancement: str, segmentation: str, image_size: int) -> None:
    """Workers write straight into the memory-mapped cache file (no large arrays sent between processes)."""
    array = np.load(destination, mmap_mode="r+")
    for offset, path in enumerate(paths):
        array[start + offset] = preprocess_image(path, enhancement, segmentation, image_size)
    array.flush()
    del array


def build_cache(paths: list[str], enhancement: str, segmentation: str, image_size: int, cache_dir: str | Path) -> Path:
    import os

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1("\n".join(paths).encode()).hexdigest()[:10]
    target = cache / f"{enhancement}__{segmentation}__{image_size}__{key}.npy"
    if target.exists():
        return target
    partial = cache / f"{target.stem}.{os.getpid()}.partial.npy"
    array = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(len(paths), image_size, image_size, 3))
    del array
    step = 128
    Parallel(n_jobs=4)(
        delayed(_process_chunk)(paths[i : i + step], i, str(partial), enhancement, segmentation, image_size)
        for i in range(0, len(paths), step)
    )
    partial.replace(target)
    return target


class CachedImageDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, cache_file: Path, rows: np.ndarray, labels: np.ndarray, training: bool) -> None:
        self.array = np.load(cache_file, mmap_mode="r")
        self.rows = rows
        self.labels = labels
        self.transform = ImagePreprocessor(enhancement="original", segmentation="none", training=training)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = np.array(self.array[self.rows[index]])
        return self.transform(image=image)["image"], int(self.labels[index])


# --------------------------------------------------------------------------- benchmarks
def _balanced_sample(manifest: pd.DataFrame, sample_size: int, seed: int, exclude: str | None = None) -> pd.DataFrame:
    candidates = manifest[manifest["split"] == "validation"]
    if exclude:
        candidates = candidates[candidates["label"] != exclude]
    per_class = max(1, sample_size // candidates["label"].nunique())
    return pd.concat(
        [g.sample(n=min(len(g), per_class), random_state=seed) for _, g in candidates.groupby("label", sort=True)],
        ignore_index=True,
    )


def benchmark_enhancement(manifest: pd.DataFrame, output_dir: Path, sample_size: int, seed: int) -> pd.DataFrame:
    """Same metrics and composite score as the original benchmark (validation images only)."""
    rows = []
    for row in _balanced_sample(manifest, sample_size, seed).itertuples(index=False):
        image = cv2.cvtColor(cv2.imread(row.path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for name, method in ENHANCEMENT_METHODS.items():
            rows.append({"method": name, "label": row.label, **image_quality_metrics(method(image))})
    detailed = pd.DataFrame(rows)
    summary = detailed.groupby("method")[["entropy", "contrast", "sharpness"]].mean()
    standardized = (summary - summary.mean()) / summary.std(ddof=0).replace(0, 1)
    summary["quality_proxy"] = standardized.mean(axis=1)
    summary = summary.sort_values("quality_proxy", ascending=False).reset_index()
    summary["rank"] = np.arange(1, len(summary) + 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(output_dir / "enhancement_detailed.csv", index=False)
    summary.to_csv(output_dir / "enhancement_comparison.csv", index=False)
    return summary


def benchmark_segmentation(
    manifest: pd.DataFrame, output_dir: Path, sample_size: int, seed: int, enhancement: str, image_size: int
) -> pd.DataFrame:
    """Proxy-score benchmark on validation tumour-class images, applied AFTER the selected enhancement,
    i.e. on the same input that the segmentation stage receives inside the pipeline."""
    rows = []
    for row in _balanced_sample(manifest, sample_size, seed, exclude="Healthy").itertuples(index=False):
        image = preprocess_image(row.path, enhancement, "none", image_size)
        for name, method in SEGMENTATION_METHODS.items():
            rows.append({"method": name, "label": row.label, **segmentation_proxy_metrics(image, method(image))})
    detailed = pd.DataFrame(rows)
    summary = (
        detailed.groupby("method")[["contrast", "compactness", "area_plausibility", "proxy_score"]]
        .mean()
        .sort_values("proxy_score", ascending=False)
        .reset_index()
    )
    summary["rank"] = np.arange(1, len(summary) + 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(output_dir / "segmentation_detailed.csv", index=False)
    summary.to_csv(output_dir / "segmentation_comparison.csv", index=False)
    return summary


def extract_embeddings(model: MultiScaleClassifier, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    features, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            features.append(model.encode(images.to(device)).float().cpu().numpy())
            labels.append(np.asarray(targets))
    return np.concatenate(features), np.concatenate(labels)


def fair_selectors(feature_count: int, sample_count: int) -> dict[str, object]:
    """Every selector receives standardized features, so the comparison isolates selection itself."""
    selectors: dict[str, object] = {}
    for name, selector in feature_selectors(feature_count, sample_count).items():
        if name == "none":
            selectors[name] = StandardScaler()
        elif name == "pca":
            selectors[name] = selector  # already StandardScaler -> PCA
        else:
            selectors[name] = make_pipeline(StandardScaler(), selector)
    return selectors


def benchmark_features(
    train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray, output_dir: Path
) -> pd.DataFrame:
    rows = []
    candidates = {"none (unscaled, original submission)": None, **fair_selectors(train_x.shape[1], train_x.shape[0])}
    for name, selector in candidates.items():
        started = time.perf_counter()
        if selector is None:
            selected_train, selected_val = train_x, val_x
        else:
            selected_train = selector.fit_transform(train_x, train_y)
            selected_val = selector.transform(val_x)
        classifier = LogisticRegression(max_iter=2000, random_state=42).fit(selected_train, train_y)
        prediction = classifier.predict(selected_val)
        rows.append(
            {
                "method": name,
                "selected_features": selected_train.shape[1],
                "accuracy": accuracy_score(val_y, prediction),
                "macro_f1": f1_score(val_y, prediction, average="macro"),
                "seconds": time.perf_counter() - started,
            }
        )
    result = pd.DataFrame(rows)
    ranked = result[~result["method"].str.contains("original submission")].sort_values("macro_f1", ascending=False)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    result = pd.concat([ranked, result[result["method"].str.contains("original submission")]], ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "feature_optimization_comparison.csv", index=False)
    return result


# --------------------------------------------------------------------------- evaluation
def bootstrap_intervals(
    labels: np.ndarray, probabilities: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """Cluster (near-duplicate family) bootstrap percentile intervals."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    classes = probabilities.shape[1]
    values = []
    for _ in range(n_boot):
        index = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        y, p = labels[index], probabilities[index]
        if len(np.unique(y)) < classes:
            continue
        values.append(_metrics(y, p))
    table = pd.DataFrame(values)
    return {m: (float(table[m].quantile(0.025)), float(table[m].quantile(0.975))) for m in METRICS}


def paired_difference_interval(
    labels: np.ndarray, reference: list[np.ndarray], candidate: list[np.ndarray], groups: np.ndarray,
    n_boot: int = 2000, seed: int = 0,
) -> tuple[float, float, float]:
    """Macro-F1 difference candidate − reference on the same test images, averaged over seeds, with a paired
    cluster-bootstrap 95% interval. `reference` and `candidate` hold one prediction array per seed (same order);
    every resample of near-duplicate families is applied to all seeds and both configurations."""
    if len(reference) != len(candidate):
        raise ValueError("reference and candidate need one prediction array per seed")
    classes = np.unique(labels)

    def difference(index: np.ndarray) -> float:
        return float(np.mean([
            f1_score(labels[index], c[index], average="macro", labels=classes, zero_division=0)
            - f1_score(labels[index], r[index], average="macro", labels=classes, zero_division=0)
            for r, c in zip(reference, candidate)
        ]))

    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    resampled = [difference(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]))
                 for _ in range(n_boot)]
    low, high = np.percentile(resampled, [2.5, 97.5])
    return difference(np.arange(len(labels))), float(low), float(high)


def per_class_intervals(labels: np.ndarray, predictions: np.ndarray, groups: np.ndarray,
                        n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per-class precision, recall and F1 with 95% cluster-bootstrap intervals (resampling near-duplicate families)."""
    classes = np.unique(labels)

    def scores(index: np.ndarray) -> np.ndarray:
        values = precision_recall_fscore_support(labels[index], predictions[index], labels=classes, zero_division=0)
        return np.array(values[:3])

    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    resampled = np.array([scores(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]))
                          for _ in range(n_boot)])
    point = scores(np.arange(len(labels)))
    low, high = np.percentile(resampled, 2.5, axis=0), np.percentile(resampled, 97.5, axis=0)
    rows = []
    for i, name in enumerate(classes):
        row = {"class": name, "support": int((labels == name).sum())}
        for j, metric in enumerate(("precision", "recall", "f1")):
            row.update({metric: point[j, i], f"{metric}_ci_low": low[j, i], f"{metric}_ci_high": high[j, i]})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_stage_comparison(protocol_root: str | Path, stages: list[str], baseline: str, models: list[str],
                            seeds: list[int], n_boot: int = 2000) -> pd.DataFrame:
    """Paired comparison of every stage with the baseline from the saved test predictions of each run."""
    root = Path(protocol_root)

    def load(stage: str, seed: int, model: str) -> pd.DataFrame:
        return pd.read_csv(root / stage / f"seed{seed}" / model / "test_predictions.csv")

    reference_frame = load(baseline, seeds[0], models[0])
    labels, groups = reference_frame["label"].to_numpy(), reference_frame["family"].to_numpy()
    rows = []
    for model in models:
        reference = []
        for seed in seeds:
            frame = load(baseline, seed, model)
            if not frame["path"].equals(reference_frame["path"]):
                raise ValueError(f"Test images differ between runs ({baseline}, seed {seed}, {model})")
            reference.append(frame["predicted"].to_numpy())
        for stage in stages:
            candidate = []
            for seed in seeds:
                frame = load(stage, seed, model)
                if not frame["path"].equals(reference_frame["path"]):
                    raise ValueError(f"Test images differ between runs ({stage}, seed {seed}, {model})")
                candidate.append(frame["predicted"].to_numpy())
            delta, low, high = paired_difference_interval(labels, reference, candidate, groups, n_boot=n_boot)
            rows.append({"model": model, "stage": stage, "macro_f1_difference": delta, "ci_low": low, "ci_high": high,
                         "seeds": len(seeds), "resamples": n_boot})
    return pd.DataFrame(rows)


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision_macro": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
        "auc_macro_ovr": roc_auc_score(labels, probabilities, average="macro", multi_class="ovr"),
    }


def save_evaluation(
    labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    test_rows: pd.DataFrame,
    output: Path,
    title: str,
) -> dict[str, float]:
    output.mkdir(parents=True, exist_ok=True)
    metrics = _metrics(labels, probabilities)
    intervals = bootstrap_intervals(labels, probabilities, test_rows["family"].to_numpy())
    for name, (low, high) in intervals.items():
        metrics[f"{name}_ci_low"] = low
        metrics[f"{name}_ci_high"] = high
    metrics["test_images"] = int(len(labels))
    metrics["errors"] = int((probabilities.argmax(1) != labels).sum())
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = classification_report(labels, probabilities.argmax(1), target_names=class_names, output_dict=True, zero_division=0)
    (output / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    predictions = test_rows[["path", "label", "family"]].copy()
    predictions["predicted"] = [class_names[i] for i in probabilities.argmax(1)]
    for index, name in enumerate(class_names):
        predictions[f"p_{name}"] = probabilities[:, index]
    predictions.to_csv(output / "test_predictions.csv", index=False)

    matrix = confusion_matrix(labels, probabilities.argmax(1), labels=np.arange(len(class_names)))
    np.savetxt(output / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    short = [c.replace("Hepatocellular_Carcinoma", "HCC").replace("Cholangiocarcinoma", "Cholangio.") for c in class_names]
    plt.figure(figsize=(6.4, 5.4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=short, yticklabels=short, cbar=False)
    plt.title(title, fontsize=10)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=300)
    plt.close()

    binary = label_binarize(labels, classes=np.arange(len(class_names)))
    plt.figure(figsize=(6.4, 5.4))
    for index, name in enumerate(short):
        fpr, tpr, _ = roc_curve(binary[:, index], probabilities[:, index])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title(title, fontsize=10)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output / "roc_curves.png", dpi=300)
    plt.close()
    return metrics


def plot_history(history: pd.DataFrame, path: Path, title: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train")
    axes[0].plot(history["epoch"], history["validation_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["validation_macro_f1"], color="#00876c")
    axes[1].set(title="Validation macro F1", xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1.02))
    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


# --------------------------------------------------------------------------- feature-optimised head (A3)
def train_feature_head(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    classes: int,
    seed: int,
    device: torch.device,
    max_epochs: int = 200,
    patience: int = 10,
) -> tuple[nn.Module, pd.DataFrame]:
    """Same head as the end-to-end classifier (512-ReLU-Dropout 0.3-C), trained on optimised features."""
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(train_x.shape[1], 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    tx, ty = torch.tensor(train_x, dtype=torch.float32), torch.tensor(train_y)
    vx, vy = torch.tensor(val_x, dtype=torch.float32, device=device), torch.tensor(val_y, device=device)
    generator = torch.Generator().manual_seed(seed)
    best_state, best_loss, wait, history = deepcopy(head.state_dict()), float("inf"), 0, []
    for epoch in range(1, max_epochs + 1):
        head.train()
        for batch in torch.randperm(len(tx), generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(tx[batch].to(device)), ty[batch].to(device))
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            logits = head(vx)
            validation_loss = float(nn.functional.cross_entropy(logits, vy, label_smoothing=0.05))
            validation_f1 = f1_score(val_y, logits.argmax(1).cpu().numpy(), average="macro")
        history.append({"epoch": epoch, "validation_loss": validation_loss, "validation_macro_f1": validation_f1})
        if validation_loss < best_loss:
            best_loss, best_state, wait = validation_loss, deepcopy(head.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    head.load_state_dict(best_state)
    return head, pd.DataFrame(history)


# --------------------------------------------------------------------------- protocol driver
class Protocol:
    """One split definition (image-level or grouped) and everything run on it."""

    def __init__(self, name: str, manifest: pd.DataFrame, config: dict, output_root: Path) -> None:
        self.name = name
        self.manifest = manifest.reset_index(drop=True)
        self.config = config
        self.root = output_root / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.cache_dir = output_root / "cache"
        self.class_names = sorted(self.manifest["label"].unique())
        self.class_index = {c: i for i, c in enumerate(self.class_names)}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.manifest.to_csv(self.root / "split_manifest.csv", index=False)

    # ---- benchmarks and method selection (validation data only)
    def select_methods(self) -> dict[str, str]:
        selection_path = self.root / "selection.json"
        if selection_path.exists():
            return json.loads(selection_path.read_text(encoding="utf-8"))
        bench = self.config["benchmarks"]
        seed = self.config["seed"]
        size = self.config["image_size"]
        enhancement = benchmark_enhancement(self.manifest, self.root / "benchmarks" / "enhancement", bench["enhancement_samples"], seed)
        best_enhancement = enhancement.iloc[0]["method"]
        segmentation = benchmark_segmentation(
            self.manifest, self.root / "benchmarks" / "segmentation", bench["segmentation_samples"], seed, best_enhancement, size
        )
        best_segmentation = segmentation.iloc[0]["method"]
        loaders = self.loaders(best_enhancement, best_segmentation, augment_train=False)
        seed_everything(seed)
        model = MultiScaleClassifier(bench["feature_backbone"], len(self.class_names), pretrained=True).to(self.device)
        freeze_backbone(model)
        train_x, train_y = extract_embeddings(model, loaders["train"], self.device)
        val_x, val_y = extract_embeddings(model, loaders["validation"], self.device)
        features = benchmark_features(train_x, train_y, val_x, val_y, self.root / "benchmarks" / "features")
        selection = {
            "enhancement": best_enhancement,
            "segmentation": best_segmentation,
            "feature_optimization": features.iloc[0]["method"],
            "rule": "rank-1 method of each benchmark computed on the validation partition only",
        }
        selection_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
        return selection

    # ---- data
    def loaders(self, enhancement: str, segmentation: str, augment_train: bool = True) -> dict[str, DataLoader]:
        cache = build_cache(self.manifest["path"].tolist(), enhancement, segmentation, self.config["image_size"], self.cache_dir)
        result = {}
        batch = self.config["training"]["batch_size"]
        for split in ("train", "validation", "test"):
            rows = np.flatnonzero(self.manifest["split"].to_numpy() == split)
            labels = self.manifest.loc[rows, "label"].map(self.class_index).to_numpy()
            dataset = CachedImageDataset(cache, rows, labels, training=(split == "train" and augment_train))
            result[split] = DataLoader(dataset, batch_size=batch, shuffle=(split == "train" and augment_train), num_workers=0,
                                       pin_memory=torch.cuda.is_available())
        return result

    def test_rows(self) -> pd.DataFrame:
        return self.manifest[self.manifest["split"] == "test"].reset_index(drop=True)

    # ---- stage runs
    def run_end_to_end(self, stage: str, enhancement: str, segmentation: str, backbone: str, seed: int) -> dict:
        output = self.root / stage / f"seed{seed}" / backbone
        if (output / "metrics.json").exists():
            return json.loads((output / "run.json").read_text(encoding="utf-8"))
        settings = self.config["training"]
        loaders = self.loaders(enhancement, segmentation)
        seed_everything(seed)
        model = MultiScaleClassifier(backbone, len(self.class_names), pretrained=settings["pretrained"])
        started = time.perf_counter()
        model, history = train_model(
            model, loaders["train"], loaders["validation"], self.device,
            settings["epochs"], settings["learning_rate"], settings["weight_decay"], settings["patience"],
        )
        seconds = time.perf_counter() - started
        output.mkdir(parents=True, exist_ok=True)
        history.to_csv(output / "training_history.csv", index=False)
        plot_history(history, output / "training_history.png", f"{backbone} | {stage} | {self.name} split | seed {seed}")
        torch.save({"state_dict": model.state_dict(), "backbone": backbone, "class_names": self.class_names,
                    "enhancement": enhancement, "segmentation": segmentation}, output / "best_model.pt")
        _, labels, probabilities = predict(model, loaders["test"], nn.CrossEntropyLoss(), self.device)
        metrics = save_evaluation(labels, probabilities, self.class_names, self.test_rows(), output,
                                  f"{backbone} | {stage} | {self.name} split")
        run = {
            "protocol": self.name, "stage": stage, "model": backbone, "seed": seed,
            "enhancement": enhancement, "segmentation": segmentation, "feature_optimization": "none (end-to-end head)",
            "epochs_run": int(history["epoch"].max()), "best_epoch": int(history.loc[history["validation_loss"].idxmin(), "epoch"]),
            "training_seconds": seconds, "device": str(self.device), **metrics,
        }
        (output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return run

    def run_feature_stage(self, source_stage: str, stage: str, selection: dict, backbone: str, seed: int) -> dict:
        output = self.root / stage / f"seed{seed}" / backbone
        if (output / "metrics.json").exists():
            return json.loads((output / "run.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(self.root / source_stage / f"seed{seed}" / backbone / "best_model.pt",
                                map_location=self.device, weights_only=True)
        model = MultiScaleClassifier(backbone, len(self.class_names), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        loaders = self.loaders(selection["enhancement"], selection["segmentation"], augment_train=False)
        train_x, train_y = extract_embeddings(model, loaders["train"], self.device)
        val_x, val_y = extract_embeddings(model, loaders["validation"], self.device)
        test_x, test_y = extract_embeddings(model, loaders["test"], self.device)
        method = selection["feature_optimization"]
        selector = fair_selectors(train_x.shape[1], train_x.shape[0])[method]
        started = time.perf_counter()
        train_z = selector.fit_transform(train_x, train_y)
        val_z, test_z = selector.transform(val_x), selector.transform(test_x)
        head, history = train_feature_head(train_z, train_y, val_z, val_y, len(self.class_names), seed, self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(head(torch.tensor(test_z, dtype=torch.float32, device=self.device)), 1).cpu().numpy()
        seconds = time.perf_counter() - started
        output.mkdir(parents=True, exist_ok=True)
        history.to_csv(output / "head_training_history.csv", index=False)
        metrics = save_evaluation(test_y, probabilities, self.class_names, self.test_rows(), output,
                                  f"{backbone} | {stage} | {self.name} split")
        run = {
            "protocol": self.name, "stage": stage, "model": backbone, "seed": seed,
            "enhancement": selection["enhancement"], "segmentation": selection["segmentation"],
            "feature_optimization": f"{method} ({train_z.shape[1]} features) + retrained head",
            "epochs_run": int(history["epoch"].max()), "best_epoch": int(history.loc[history["validation_loss"].idxmin(), "epoch"]),
            "training_seconds": seconds, "device": str(self.device), **metrics,
        }
        (output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        return run

    def run_ablation(self, models: list[str], seeds: list[int]) -> pd.DataFrame:
        selection = self.select_methods()
        stages = [
            ("A0_baseline", "original", "none"),
            ("A1_enhancement", selection["enhancement"], "none"),
            ("A2_enhancement_segmentation", selection["enhancement"], selection["segmentation"]),
        ]
        runs = []
        for seed in seeds:
            for stage, enhancement, segmentation in stages:
                for backbone in models:
                    print(f"[{self.name}] seed {seed} {stage} {backbone}", flush=True)
                    runs.append(self.run_end_to_end(stage, enhancement, segmentation, backbone, seed))
                    pd.DataFrame(runs).to_csv(self.root / "ablation_runs.csv", index=False)
            for backbone in models:
                print(f"[{self.name}] seed {seed} A3_full_framework {backbone}", flush=True)
                runs.append(self.run_feature_stage("A2_enhancement_segmentation", "A3_full_framework", selection, backbone, seed))
                pd.DataFrame(runs).to_csv(self.root / "ablation_runs.csv", index=False)
        return pd.DataFrame(runs)

    def run_controls(self, models: list[str], seeds: list[int]) -> pd.DataFrame:
        """Shortcut controls: identical training, but the input keeps only the body or only the corners."""
        runs = []
        for seed in seeds:
            for stage, control in (("C1_body_only", "control-body_only"), ("C2_corners_only", "control-corners_only")):
                for backbone in models:
                    print(f"[{self.name}] seed {seed} {stage} {backbone}", flush=True)
                    runs.append(self.run_end_to_end(stage, "original", control, backbone, seed))
                    pd.DataFrame(runs).to_csv(self.root / "control_runs.csv", index=False)
        return pd.DataFrame(runs)
