from __future__ import annotations

import polars as pl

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
