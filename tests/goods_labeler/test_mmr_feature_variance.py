"""Tests for goods_labeler.mmr_feature_variance."""

from __future__ import annotations

import polars as pl
import pytest

from goods_labeler.mmr_feature_variance import (
    additive_ols_delta_r2_tables,
    marginal_eta_omega_table,
)


def test_marginal_eta_sq_ordering_and_range() -> None:
    # Feature "drv" fully separates high vs low MMR; "flat" is constant.
    combos = pl.DataFrame(
        {
            "mmr": [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
            "drv": ["a", "a", "a", "b", "b", "b"],
            "flat": ["x", "x", "x", "x", "x", "x"],
        }
    )
    feature_sources = ("drv", "flat")
    out = marginal_eta_omega_table(combos, feature_sources, harbor_step=0.25)
    assert out.height == 2
    by_feat = {row["feature"]: row for row in out.iter_rows(named=True)}
    assert by_feat["drv"]["eta_sq"] > by_feat["flat"]["eta_sq"]
    assert 0 < by_feat["drv"]["eta_sq"] <= 1
    assert by_feat["flat"]["eta_sq"] == pytest.approx(0.0)


def test_additive_ols_returns_tables_and_r2_in_unit_interval() -> None:
    combos = pl.DataFrame(
        {
            "mmr": [1.0, 2.0, 3.0, 4.0],
            "f1": ["p", "p", "q", "q"],
            "f2": ["u", "v", "u", "v"],
        }
    )
    summary, delta = additive_ols_delta_r2_tables(
        combos, ("f1", "f2"), harbor_step=0.25
    )
    assert summary is not None and delta is not None
    r2 = summary.row(0, named=True)["r2_full"]
    assert 0 <= r2 <= 1
    assert delta.height == 2


def test_additive_ols_none_when_no_feature_columns() -> None:
    combos = pl.DataFrame({"mmr": [1.0, 2.0]})
    summary, delta = additive_ols_delta_r2_tables(
        combos, ("missing_col",), harbor_step=0.25
    )
    assert summary is None and delta is None
