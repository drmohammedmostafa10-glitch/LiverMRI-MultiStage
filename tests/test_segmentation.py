import numpy as np

from liver_cancer.segmentation import SEGMENTATION_METHODS, segmentation_proxy_metrics


def test_all_segmenters_return_binary_masks() -> None:
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[12:36, 12:36] = 210

    assert len(SEGMENTATION_METHODS) == 6
    for method in SEGMENTATION_METHODS.values():
        mask = method(image)
        metrics = segmentation_proxy_metrics(image, mask)
        assert mask.shape == image.shape[:2]
        assert set(np.unique(mask)).issubset({0, 255})
        assert all(np.isfinite(value) for value in metrics.values())