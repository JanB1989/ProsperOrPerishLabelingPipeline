from __future__ import annotations

import polars as pl
import pytest

from feature_generation.baseline_parquet import DEALBREAKER_COLUMN
from mod_injector.broadcast import keep_scores_for_raw_material_rows
from mod_injector.validation import check_export_raw_material_coverage


def _baseline() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "location_tag": ["coffee_ok", "wheat_ok", "forced", "empty_slot"],
            "raw_material": ["coffee", "wheat", "tea", None],
            "super_region": ["america", "europe", "asia", "africa"],
        }
    )


def test_keep_scores_for_all_raw_material_rows_not_only_trade_good() -> None:
    df = pl.DataFrame(
        {
            "raw_material": ["coffee", "wheat", None],
            "mmr": [1.0, 2.0, 3.0],
            "productivity": [0.1, 0.2, 0.3],
            "mu": [10.0, 11.0, 12.0],
        }
    )

    out = keep_scores_for_raw_material_rows(df)

    assert out["mmr"].to_list() == [1.0, 2.0, None]
    assert out["productivity"].to_list() == [0.1, 0.2, None]
    assert out["mu"].to_list() == [10.0, 11.0, None]


def test_export_coverage_accepts_forced_plus_labeler_partition() -> None:
    scores = pl.DataFrame(
        {
            "location_tag": ["coffee_ok", "wheat_ok", "forced", "empty_slot"],
            "good": ["coffee", "coffee", "coffee", "coffee"],
            "productivity": [0.1, 0.2, -1.0, None],
            "mmr": [1.0, 2.0, None, None],
            DEALBREAKER_COLUMN: [False, False, True, False],
        }
    )

    report = check_export_raw_material_coverage(scores, _baseline(), "coffee", strict=True)

    assert report.ok
    assert report.forced_dealbreaker_rows == 1
    assert report.labeler_broadcast_rows == 2
    assert report.rows_with_raw_material == 3


def test_export_coverage_rejects_missing_productivity() -> None:
    scores = pl.DataFrame(
        {
            "location_tag": ["coffee_ok", "wheat_ok", "forced"],
            "good": ["coffee", "coffee", "coffee"],
            "productivity": [0.1, None, -1.0],
            "mmr": [1.0, 2.0, None],
            DEALBREAKER_COLUMN: [False, False, True],
        }
    )

    with pytest.raises(ValueError, match="missing_productivity=1"):
        check_export_raw_material_coverage(scores, _baseline(), "coffee", strict=True)


def test_export_coverage_rejects_missing_mmr_for_non_forced_row() -> None:
    scores = pl.DataFrame(
        {
            "location_tag": ["coffee_ok", "wheat_ok", "forced"],
            "good": ["coffee", "coffee", "coffee"],
            "productivity": [0.1, 0.2, -1.0],
            "mmr": [1.0, None, None],
            DEALBREAKER_COLUMN: [False, False, True],
        }
    )

    with pytest.raises(ValueError, match="missing_mmr=1"):
        check_export_raw_material_coverage(scores, _baseline(), "coffee", strict=True)
