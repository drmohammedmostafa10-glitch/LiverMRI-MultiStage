import numpy as np

from liver_cancer.enhancement import ENHANCEMENT_METHODS, image_quality_metrics


def test_all_enhancements_preserve_image_contract() -> None:
    image = np.random.default_rng(42).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

    assert len(ENHANCEMENT_METHODS) == 6
    for method in ENHANCEMENT_METHODS.values():
        result = method(image)
        metrics = image_quality_metrics(result)
        assert result.shape == image.shape
        assert result.dtype == np.uint8
        assert all(np.isfinite(value) for value in metrics.values())