from __future__ import annotations

import polars as pl

from mod_injector.writer import build_location_to_goods


def test_build_location_to_goods_rounds_and_sorts() -> None:
    df = pl.DataFrame(
        {
            "location_tag": ["b", "b", "a"],
            "good": ["fish", "fish", "fish"],
            "productivity": [0.333, 0.334, -0.004],
        }
    )
    loc = build_location_to_goods(df, round_decimals=2, drop_zero=True)
    assert "a" not in loc
    assert loc["b"] == [("fish", 0.33)]


def test_build_location_to_goods_means_duplicates() -> None:
    df = pl.DataFrame(
        {
            "location_tag": ["x", "x"],
            "good": ["fish", "fish"],
            "productivity": [0.2, 0.4],
        }
    )
    loc = build_location_to_goods(df, round_decimals=2, drop_zero=False)
    assert loc["x"] == [("fish", 0.3)]


def test_build_location_to_goods_skips_null_productivity() -> None:
    df = pl.DataFrame(
        {
            "location_tag": ["x", "y"],
            "good": ["fish", "fish"],
            "productivity": [None, 0.25],
        }
    )
    loc = build_location_to_goods(df, round_decimals=2, drop_zero=False)
    assert "x" not in loc
    assert loc["y"] == [("fish", 0.25)]
