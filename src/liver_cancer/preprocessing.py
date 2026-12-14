from __future__ import annotations

import random

import cv2
import numpy as np
import torch

from liver_cancer.enhancement import ENHANCEMENT_METHODS
from liver_cancer.segmentation import SEGMENTATION_METHODS

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ImagePreprocessor:
    def __init__(self, enhancement: str = "neutrosophic", segmentation: str = "none", training: bool = False) -> None:
        if enhancement not in ENHANCEMENT_METHODS:
            raise ValueError(f"Unknown enhancement method: {enhancement}")
        if segmentation != "none" and segmentation not in SEGMENTATION_METHODS:
            raise ValueError(f"Unknown segmentation method: {segmentation}")
        self.enhancement = enhancement
        self.segmentation = segmentation
        self.training = training

    def __call__(self, *, image: np.ndarray) -> dict[str, torch.Tensor]:
        image = ENHANCEMENT_METHODS[self.enhancement](image)
        if self.segmentation != "none":
            mask = SEGMENTATION_METHODS[self.segmentation](image)
            image = cv2.bitwise_and(image, image, mask=mask)

        if self.training:
            if random.random() < 0.5:
                image = np.fliplr(image)
            if random.random() < 0.5:
                image = np.flipud(image)
            angle = random.uniform(-12.0, 12.0)
            matrix = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), angle, 1.0)
            image = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT_101)

        normalized = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
        return {"image": tensor}
