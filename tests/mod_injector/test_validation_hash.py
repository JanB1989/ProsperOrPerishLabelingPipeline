from __future__ import annotations

import pytest
import polars as pl

from mod_injector.validation import check_hash_broadcast_consistency


def test_hash_consistency_raises_on_conflict() -> None:
    df = pl.DataFrame({"feature_hash": [1, 1], "mmr": [1.0, 2.0]})
    with pytest.raises(ValueError, match="feature_hash"):
        check_hash_broadcast_consistency(df)


def test_hash_consistency_ok_when_unique_per_hash() -> None:
    df = pl.DataFrame({"feature_hash": [1, 2], "mmr": [1.0, 2.0]})
    check_hash_broadcast_consistency(df)
