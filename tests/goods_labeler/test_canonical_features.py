"""Tests for feature-hash canonical tags and ranking normalization."""

from __future__ import annotations

import polars as pl

from goods_labeler.canonical_features import feature_canonical_maps_from_frame


def test_canonical_pool_matches_unique_hash_count():
    df = pl.DataFrame(
        {
            "location_tag": ["zebra_a", "apple_b", "zebra_a_dup", "m_c"],
            "feature_hash": [1, 2, 1, 3],
        }
    )
    m = feature_canonical_maps_from_frame(df)
    assert len(m.canonical_tags) == 3
    assert len(m.hash_to_canonical_tag) == 3
    # hash 1: min tag lexicographically among rows with hash 1
    assert m.hash_to_canonical_tag[1] == "zebra_a"
    assert m.hash_to_canonical_tag[2] == "apple_b"
    assert m.hash_to_canonical_tag[3] == "m_c"


def test_normalize_merges_same_hash_preserves_order():
    df = pl.DataFrame(
        {
            "location_tag": ["a_loc", "b_loc", "c_loc"],
            "feature_hash": [10, 10, 20],
        }
    )
    m = feature_canonical_maps_from_frame(df)
    # canonical for 10 is "a_loc" (min of a_loc, b_loc)
    assert m.normalize_ranking_tags(["b_loc", "c_loc", "a_loc"]) == ["a_loc", "c_loc"]
    assert m.normalize_ranking_tags(["b_loc", "a_loc"]) is None  # only one distinct hash
    assert m.normalize_ranking_tags(["unknown"]) is None
