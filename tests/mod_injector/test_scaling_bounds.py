from __future__ import annotations

import polars as pl
import pytest

from mod_injector.scaling import apply_scale


def _mmr_frame() -> pl.DataFrame:
    return pl.DataFrame({"mmr": [0.0, 10.0, 20.0, None]})


def test_rank_uniform_bounds() -> None:
    out = apply_scale(_mmr_frame(), mode="rank_uniform", mmr_col="mmr", out_col="p")
    s = out["p"].drop_nulls()
    assert float(s.min()) >= -1.0
    assert float(s.max()) <= 1.0


def test_min_max_linear_bounds() -> None:
    out = apply_scale(_mmr_frame(), mode="min_max_linear", mmr_col="mmr", out_col="p")
    s = out["p"].drop_nulls()
    assert float(s.min()) >= -1.0
    assert float(s.max()) <= 1.0


def test_linear_percentile_bounds() -> None:
    out = apply_scale(
        _mmr_frame(),
        mode="linear_percentile",
        mmr_col="mmr",
        out_col="p",
        low_q=0.05,
        high_q=0.95,
        apply_nudge=True,
    )
    s = out["p"].drop_nulls()
    assert float(s.min()) >= -1.0
    assert float(s.max()) <= 1.0


def test_tanh_iqr_bounds() -> None:
    out = apply_scale(_mmr_frame(), mode="tanh_iqr", mmr_col="mmr", out_col="p", k=1.0)
    s = out["p"].drop_nulls()
    assert float(s.min()) >= -1.0
    assert float(s.max()) <= 1.0


def test_mmr_mean_center_updates_column() -> None:
    out = apply_scale(
        _mmr_frame(), mode="rank_uniform", mmr_col="mmr", out_col="p", mmr_mean_center=True
    )
    m = float(out["mmr"].drop_nulls().mean())
    assert abs(m) < 1e-9


def test_mmr_mean_center_disabled_preserves_mean() -> None:
    out = apply_scale(
        _mmr_frame(), mode="rank_uniform", mmr_col="mmr", out_col="p", mmr_mean_center=False
    )
    m = float(out["mmr"].drop_nulls().mean())
    assert abs(m - 10.0) < 1e-9


def test_output_bounds_remap_non_null_values() -> None:
    out = apply_scale(
        _mmr_frame(),
        mode="rank_uniform",
        mmr_col="mmr",
        out_col="p",
        output_min=-0.6,
        output_max=0.4,
    )

    values = out["p"].to_list()
    assert values[:3] == pytest.approx([-0.6, -0.1, 0.4])
    assert values[3] is None
    s = out["p"].drop_nulls()
    assert float(s.min()) >= -0.6
    assert float(s.max()) <= 0.4
