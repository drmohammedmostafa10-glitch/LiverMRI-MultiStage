from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class DatasetAudit:
    root: str
    image_count: int
    class_counts: dict[str, int]
    image_sizes: dict[str, int]
    image_modes: dict[str, int]
    unreadable: list[str]
    duplicate_groups: int
    duplicate_images: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def discover_images(dataset_root: str | Path) -> pd.DataFrame:
    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    records = [
        {"path": str(path.resolve()), "label": path.parent.name}
        for path in sorted(root.glob("*/*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not records:
        raise ValueError(f"No supported images found below {root}")
    return pd.DataFrame.from_records(records)


def _sha256(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def audit_dataset(
    dataset_root: str | Path,
    output_path: str | Path | None = None,
    check_duplicates: bool = False,
) -> DatasetAudit:
    frame = discover_images(dataset_root)
    sizes: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    unreadable: list[str] = []

    for path in frame["path"]:
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            unreadable.append(path)
            continue
        height, width = image.shape[:2]
        sizes[f"{width}x{height}"] += 1
        modes["grayscale" if image.ndim == 2 else f"{image.shape[2]}-channel"] += 1

    duplicate_groups = 0
    duplicate_images = 0
    if check_duplicates:
        hashes = frame["path"].map(_sha256)
        hash_counts = hashes.value_counts()
        duplicate_groups = int((hash_counts > 1).sum())
        duplicate_images = int(hash_counts[hash_counts > 1].sum())

    audit = DatasetAudit(
        root=str(Path(dataset_root).resolve()),
        image_count=len(frame),
        class_counts={key: int(value) for key, value in frame["label"].value_counts().sort_index().items()},
        image_sizes=dict(sorted(sizes.items())),
        image_modes=dict(sorted(modes.items())),
        unreadable=unreadable,
        duplicate_groups=duplicate_groups,
        duplicate_images=duplicate_images,
    )
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(asdict(audit), indent=2), encoding="utf-8")
    return audit


def create_stratified_splits(
    dataset_root: str | Path,
    output_path: str | Path,
    seed: int = 42,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> pd.DataFrame:
    if validation_fraction <= 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than one")

    frame = discover_images(dataset_root)
    train, holdout = train_test_split(
        frame,
        test_size=validation_fraction + test_fraction,
        random_state=seed,
        stratify=frame["label"],
    )
    relative_test_fraction = test_fraction / (validation_fraction + test_fraction)
    validation, test = train_test_split(
        holdout,
        test_size=relative_test_fraction,
        random_state=seed,
        stratify=holdout["label"],
    )
    train = train.assign(split="train")
    validation = validation.assign(split="validation")
    test = test.assign(split="test")
    result = pd.concat([train, validation, test], ignore_index=True).sort_values(["split", "label", "path"])

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    return result


class LiverImageDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        manifest: pd.DataFrame,
        split: str,
        image_size: int = 224,
        transform: object | None = None,
    ) -> None:
        self.frame = manifest.loc[manifest["split"] == split].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"Manifest has no rows for split '{split}'")
        self.classes = sorted(manifest["label"].unique().tolist())
        self.class_to_index = {label: index for index, label in enumerate(self.classes)}
        self.image_size = image_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        image = cv2.imread(row["path"], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to read image: {row['path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        if self.transform is not None:
            image = self.transform(image=image)["image"]  # type: ignore[operator]
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div(255.0)
        return image, self.class_to_index[row["label"]]