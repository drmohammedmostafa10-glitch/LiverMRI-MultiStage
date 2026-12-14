import numpy as np

from liver_cancer.features import feature_selectors


def test_all_feature_selectors_transform() -> None:
    generator = np.random.default_rng(42)
    features = generator.normal(size=(60, 20))
    labels = np.repeat(np.arange(3), 20)

    selectors = feature_selectors(features.shape[1], len(features))
    assert len(selectors) == 6
    for selector in selectors.values():
        transformed = selector.fit_transform(features, labels)
        assert transformed.shape[0] == len(features)
        assert transformed.shape[1] > 0