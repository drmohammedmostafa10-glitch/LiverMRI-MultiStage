from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from liver_cancer.data import LiverImageDataset
from liver_cancer.preprocessing import ImagePreprocessor
from liver_cancer.revision import (
    CachedImageDataset,
    audit_duplicates,
    build_cache,
    create_grouped_split,
    paired_difference_interval,
    per_class_intervals,
    preprocess_image,
)


def _make_dataset(root: Path) -> None:
    rng = np.random.default_rng(0)
    for label in ("class_a", "class_b"):
        folder = root / label
        folder.mkdir(parents=True)
        for index in range(12):
            base = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
            cv2.imwrite(str(folder / f"{index:03d}.png"), base)
            cv2.imwrite(str(folder / f"{index:03d}_copy.png"), base)            # byte-identical copy
            cv2.imwrite(str(folder / f"{index:03d}_flip.png"), base[:, ::-1])  # near-duplicate (flip)


def test_grouped_split_keeps_families_together(tmp_path: Path) -> None:
    _make_dataset(tmp_path / "data")
    audit = audit_duplicates(tmp_path / "data", tmp_path / "audit", threshold=0.97)
    assert audit["sha256"].nunique() == 48          # copies collapse, flips stay distinct
    assert audit[audit.is_representative]["family"].nunique() == 24  # each image + its flip form one family
    split = create_grouped_split(audit, seed=0, validation_fraction=0.2, test_fraction=0.2)
    assert len(split) == 48
    families = split.groupby("family")["split"].nunique()
    assert (families == 1).all()


def test_cached_preprocessing_matches_original_pipeline(tmp_path: Path) -> None:
    _make_dataset(tmp_path / "data")
    paths = sorted(str(p) for p in (tmp_path / "data").glob("*/*.png"))[:6]
    manifest = pd.DataFrame({"path": paths, "label": [Path(p).parent.name for p in paths], "split": "test"})
    for enhancement, segmentation in (("original", "none"), ("clahe", "kmeans"), ("neutrosophic", "none")):
        original = LiverImageDataset(manifest, "test", 32, ImagePreprocessor(enhancement, segmentation, training=False))
        cache = build_cache(paths, enhancement, segmentation, 32, tmp_path / "cache")
        cached = CachedImageDataset(cache, np.arange(len(paths)), np.zeros(len(paths), dtype=int), training=False)
        for index in range(len(paths)):
            assert torch.equal(original[index][0], cached[index][0])
        assert np.array_equal(np.load(cache)[0], preprocess_image(paths[0], enhancement, segmentation, 32))


def test_paired_difference_interval() -> None:
    rng = np.random.default_rng(1)
    labels = np.repeat(np.arange(5), 40)
    groups = np.arange(len(labels)) // 2                      # families of two correlated images
    perfect = [labels.copy(), labels.copy()]
    # identical predictions: no difference and a degenerate interval
    assert paired_difference_interval(labels, perfect, perfect, groups, n_boot=200) == (0.0, 0.0, 0.0)
    # a candidate that is wrong on 20% of the images in every seed is clearly worse than a perfect reference
    worse = []
    for _ in range(2):
        prediction = labels.copy()
        wrong = rng.choice(len(labels), size=40, replace=False)
        prediction[wrong] = (prediction[wrong] + 1) % 5
        worse.append(prediction)
    delta, low, high = paired_difference_interval(labels, perfect, worse, groups, n_boot=200)
    assert delta < 0 and low <= delta <= high < 0


def test_per_class_intervals() -> None:
    labels = np.repeat(np.array(["a", "b", "c"]), 30)
    groups = np.arange(len(labels)) // 3
    table = per_class_intervals(labels, labels.copy(), groups, n_boot=100)
    assert list(table["class"]) == ["a", "b", "c"] and (table.support == 30).all()
    assert (table[["precision", "recall", "f1", "f1_ci_low", "f1_ci_high"]] == 1.0).all().all()
    wrong = labels.copy()
    wrong[:6] = "b"                                            # six "a" images predicted as "b"
    table = per_class_intervals(labels, wrong, groups, n_boot=200).set_index("class")
    assert table.loc["a", "recall"] == 24 / 30
    assert table.loc["a", "recall_ci_low"] <= table.loc["a", "recall"] <= table.loc["a", "recall_ci_high"]
