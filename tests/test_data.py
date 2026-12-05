from pathlib import Path

import cv2
import numpy as np

from liver_cancer.data import audit_dataset, create_stratified_splits, discover_images


def _make_dataset(root: Path) -> None:
    for label, value in (("class_a", 32), ("class_b", 224)):
        folder = root / label
        folder.mkdir(parents=True)
        for index in range(20):
            image = np.full((32, 32, 3), value + index % 2, dtype=np.uint8)
            cv2.imwrite(str(folder / f"{index:03d}.jpg"), image)


def test_audit_and_stratified_splits(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _make_dataset(dataset_root)

    discovered = discover_images(dataset_root)
    audit = audit_dataset(dataset_root)
    manifest = create_stratified_splits(dataset_root, tmp_path / "manifest.csv")

    assert len(discovered) == 40
    assert audit.class_counts == {"class_a": 20, "class_b": 20}
    assert audit.image_sizes == {"32x32": 40}
    assert manifest["path"].nunique() == 40
    assert set(manifest["split"]) == {"train", "validation", "test"}
    assert all(manifest.groupby("split")["label"].nunique() == 2)