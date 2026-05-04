"""Tests for :meth:`FeatureGeneratorConfig.numeric_bucket_spec_for_column`."""

from __future__ import annotations

import pytest

from feature_generation.config import NumericBucketSpec, load_feature_generator_config

from tests.paths import REPO_ROOT

_WHEAT_YAML = REPO_ROOT / "GoodsEvaluator" / "wheat" / "config.yaml"


def test_numeric_bucket_spec_for_column_harbor_on_wheat() -> None:
    """Harbor is ``used: false`` on wheat; spec must still be visible for analysis notebooks."""
    if not _WHEAT_YAML.is_file():
        pytest.skip("wheat config.yaml not in checkout")
    fgc = load_feature_generator_config(_WHEAT_YAML)
    spec = fgc.numeric_bucket_spec_for_column("natural_harbor_suitability")
    assert spec is not None
    assert isinstance(spec, NumericBucketSpec)
    assert spec.step == 0.25


def test_numeric_bucket_spec_for_column_non_numeric_returns_none() -> None:
    if not _WHEAT_YAML.is_file():
        pytest.skip("wheat config.yaml not in checkout")
    fgc = load_feature_generator_config(_WHEAT_YAML)
    assert fgc.numeric_bucket_spec_for_column("is_coastal") is None


def test_numeric_bucket_spec_for_column_missing_returns_none() -> None:
    if not _WHEAT_YAML.is_file():
        pytest.skip("wheat config.yaml not in checkout")
    fgc = load_feature_generator_config(_WHEAT_YAML)
    assert fgc.numeric_bucket_spec_for_column("no_such_column_xyz") is None
