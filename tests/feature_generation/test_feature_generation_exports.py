"""Tests for :mod:`feature_generation` (mirrors top-level package)."""

from __future__ import annotations

from feature_generation import (
    FeatureGeneratorConfig,
    add_feature_hash_to_locations,
    load_feature_generator_config,
)


def test_public_exports():
    assert callable(add_feature_hash_to_locations)
    assert callable(load_feature_generator_config)
    assert isinstance(FeatureGeneratorConfig, type)
