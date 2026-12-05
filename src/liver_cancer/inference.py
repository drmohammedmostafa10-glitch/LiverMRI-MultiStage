from __future__ import annotations

from pathlib import Path

import cv2
import torch

from liver_cancer.models import MultiScaleClassifier
from liver_cancer.preprocessing import ImagePreprocessor


def predict_image(
    image_path: str | Path,
    checkpoint_path: str | Path,
    image_size: int = 224,
    enhancement: str = "neutrosophic",
    segmentation: str = "none",
    device: str | None = None,
) -> list[dict[str, float | str]]:
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=selected_device, weights_only=True)
    class_names = checkpoint["class_names"]
    model = MultiScaleClassifier(checkpoint["backbone"], len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(selected_device).eval()

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")
    image = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (image_size, image_size), interpolation=cv2.INTER_AREA)
    preprocessor = ImagePreprocessor(enhancement=enhancement, segmentation=segmentation, training=False)
    tensor = preprocessor(image=image)["image"].unsqueeze(0).to(selected_device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
    return sorted(
        ({"class": name, "probability": float(probabilities[index])} for index, name in enumerate(class_names)),
        key=lambda item: float(item["probability"]),
        reverse=True,
    )
