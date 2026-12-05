import pytest
import torch

from liver_cancer.models import BACKBONES, MultiScaleClassifier


@pytest.mark.parametrize("backbone", list(BACKBONES))
def test_backbone_forward_contract(backbone: str) -> None:
    model = MultiScaleClassifier(backbone, num_classes=5, pretrained=False)
    with torch.inference_mode():
        logits = model(torch.rand(1, 3, 64, 64))
    assert logits.shape == (1, 5)