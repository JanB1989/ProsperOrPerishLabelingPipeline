from __future__ import annotations

import polars as pl

from feature_generation.baseline_parquet import DEALBREAKER_COLUMN
from mod_injector.broadcast import mask_scores_to_vanilla_raw_good_rows


def test_mask_clears_scores_for_non_vanilla_non_dealbreaker() -> None:
    df = pl.DataFrame(
        {
            "raw_material": ["coffee", "tea", "wheat"],
            DEALBREAKER_COLUMN: [False, True, False],
            "mmr": [1.0, 2.0, 3.0],
            "productivity": [0.1, -0.75, 0.9],
            "mu": [10.0, 11.0, 12.0],
        }
    )
    out = mask_scores_to_vanilla_raw_good_rows(
        df, trade_good="coffee", enabled=True, productivity_col="productivity"
    )
    assert out["mmr"].to_list() == [1.0, 2.0, None]
    assert out["productivity"].to_list() == [0.1, -0.75, None]
    assert out["mu"].to_list() == [10.0, 11.0, None]


def test_mask_noop_when_disabled() -> None:
    df = pl.DataFrame(
        {
            "raw_material": ["wheat"],
            DEALBREAKER_COLUMN: [False],
            "mmr": [5.0],
        }
    )
    out = mask_scores_to_vanilla_raw_good_rows(df, trade_good="coffee", enabled=False)
    assert out["mmr"].item() == 5.0
