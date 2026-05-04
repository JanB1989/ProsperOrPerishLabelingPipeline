"""Map MMR to productivity in ``[-1, 1]`` (configurable modes)."""

from __future__ import annotations

import math
from typing import Any, Literal

import polars as pl

ScaleMode = Literal["rank_uniform", "min_max_linear", "linear_percentile", "tanh_iqr"]


def center_mmr_column(df: pl.DataFrame, *, mmr_col: str) -> pl.DataFrame:
    """Subtract mean of ``mmr_col`` (non-null only); no-op if column missing or all null."""
    if mmr_col not in df.columns:
        return df
    s = df[mmr_col].drop_nulls()
    if s.len() == 0:
        return df
    mu = float(s.mean())
    return df.with_columns((pl.col(mmr_col) - pl.lit(mu)).alias(mmr_col))


def nudge_mod_export_dead_zone(raw: float) -> float:
    if abs(raw) >= 0.005:
        return raw
    return math.copysign(0.01, raw if raw != 0.0 else -1.0)


def quantile_bounds_mmr(
    mmr: pl.Series,
    *,
    low_q: float = 0.05,
    high_q: float = 0.95,
) -> tuple[float, float]:
    s = mmr.drop_nulls()
    if s.len() == 0:
        return 0.0, 1.0
    lo = float(s.quantile(low_q))
    hi = float(s.quantile(high_q))
    if hi > lo:
        return lo, hi
    vmin = float(s.min())
    vmax = float(s.max())
    if vmax > vmin:
        return vmin, vmax
    return vmin, vmin + 1e-9


def mmr_scalar_to_productivity(
    mmr: float,
    lo: float,
    hi: float,
    *,
    apply_nudge: bool = True,
) -> float:
    span = hi - lo
    if span <= 0.0 or not math.isfinite(mmr):
        raw = 0.0
    else:
        raw = 2.0 * (mmr - lo) / span - 1.0
    raw = max(-1.0, min(1.0, raw))
    if apply_nudge:
        raw = nudge_mod_export_dead_zone(raw)
    return max(-1.0, min(1.0, raw))


def _add_productivity_rank_uniform(
    df: pl.DataFrame,
    *,
    mmr_col: str,
    out_col: str,
) -> pl.DataFrame:
    n = int(df.filter(pl.col(mmr_col).is_not_null()).height)
    if n <= 0:
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias(out_col))
    if n == 1:
        return df.with_columns(
            pl.when(pl.col(mmr_col).is_not_null())
            .then(pl.lit(0.0))
            .otherwise(None)
            .alias(out_col)
        )
    denom = float(n - 1)
    rk = pl.col(mmr_col).rank("average")
    raw = (rk - 1.0) / denom * 2.0 - 1.0
    return df.with_columns(
        pl.when(pl.col(mmr_col).is_null()).then(None).otherwise(raw).alias(out_col)
    )


def _add_productivity_min_max_linear(
    df: pl.DataFrame,
    *,
    mmr_col: str,
    out_col: str,
) -> pl.DataFrame:
    s = df[mmr_col].drop_nulls()
    if s.len() == 0:
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias(out_col))
    lo = float(s.min())
    hi = float(s.max())
    span = hi - lo
    if span <= 0.0:
        return df.with_columns(
            pl.when(pl.col(mmr_col).is_not_null())
            .then(pl.lit(0.0))
            .otherwise(None)
            .alias(out_col)
        )
    scaled = (pl.col(mmr_col) - lo) / span * 2.0 - 1.0
    clipped = scaled.clip(-1.0, 1.0)
    return df.with_columns(
        pl.when(pl.col(mmr_col).is_null()).then(None).otherwise(clipped).alias(out_col)
    )


def _add_productivity_linear_percentile(
    df: pl.DataFrame,
    *,
    mmr_col: str,
    out_col: str,
    low_q: float,
    high_q: float,
    apply_nudge: bool,
) -> pl.DataFrame:
    lo, hi = quantile_bounds_mmr(df[mmr_col], low_q=low_q, high_q=high_q)

    def _map(v: Any) -> float | None:
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if math.isnan(f):
            return None
        return mmr_scalar_to_productivity(f, lo, hi, apply_nudge=apply_nudge)

    return df.with_columns(
        pl.col(mmr_col).map_elements(_map, return_dtype=pl.Float64).alias(out_col)
    )


def _add_productivity_tanh_iqr(
    df: pl.DataFrame,
    *,
    mmr_col: str,
    out_col: str,
    k: float,
) -> pl.DataFrame:
    s = df[mmr_col].drop_nulls()
    if s.len() == 0:
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias(out_col))
    med = float(s.median())
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    spread = float(s.std()) or 1e-9 if iqr <= 0.0 else iqr
    denom = max(float(k) * spread, 1e-12)

    def _map(v: Any) -> float | None:
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if math.isnan(f):
            return None
        z = (f - med) / denom
        return max(-1.0, min(1.0, math.tanh(z)))

    return df.with_columns(
        pl.col(mmr_col).map_elements(_map, return_dtype=pl.Float64).alias(out_col)
    )


def _remap_output_bounds(
    df: pl.DataFrame,
    *,
    out_col: str,
    output_min: float | None,
    output_max: float | None,
) -> pl.DataFrame:
    if output_min is None and output_max is None:
        return df
    lo = -1.0 if output_min is None else float(output_min)
    hi = 1.0 if output_max is None else float(output_max)
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError("output_min and output_max must be finite")
    if hi < lo:
        raise ValueError("output_max must be greater than or equal to output_min")
    remapped = ((pl.col(out_col) + 1.0) / 2.0) * (hi - lo) + lo
    return df.with_columns(
        pl.when(pl.col(out_col).is_null())
        .then(None)
        .otherwise(remapped)
        .alias(out_col)
    )


def apply_scale(
    df: pl.DataFrame,
    *,
    mode: ScaleMode,
    mmr_col: str = "mmr",
    out_col: str = "productivity",
    mmr_mean_center: bool = True,
    **kwargs: Any,
) -> pl.DataFrame:
    # Mean-center updates ``mmr_col`` in the working frame (export/debug). Current scale
    # modes are translation-equivariant in ``mmr_col``, so ``out_col`` is unchanged vs raw.
    work = center_mmr_column(df, mmr_col=mmr_col) if mmr_mean_center else df
    output_min = kwargs.pop("output_min", None)
    output_max = kwargs.pop("output_max", None)
    if mode == "rank_uniform":
        scaled = _add_productivity_rank_uniform(work, mmr_col=mmr_col, out_col=out_col)
        return _remap_output_bounds(
            scaled,
            out_col=out_col,
            output_min=output_min,
            output_max=output_max,
        )
    if mode == "min_max_linear":
        scaled = _add_productivity_min_max_linear(work, mmr_col=mmr_col, out_col=out_col)
        return _remap_output_bounds(
            scaled,
            out_col=out_col,
            output_min=output_min,
            output_max=output_max,
        )
    if mode == "linear_percentile":
        low_q = float(kwargs.get("low_q", 0.05))
        high_q = float(kwargs.get("high_q", 0.95))
        apply_nudge = bool(kwargs.get("apply_nudge", True))
        scaled = _add_productivity_linear_percentile(
            work,
            mmr_col=mmr_col,
            out_col=out_col,
            low_q=low_q,
            high_q=high_q,
            apply_nudge=apply_nudge,
        )
        return _remap_output_bounds(
            scaled,
            out_col=out_col,
            output_min=output_min,
            output_max=output_max,
        )
    if mode == "tanh_iqr":
        k = float(kwargs.get("k", 1.0))
        scaled = _add_productivity_tanh_iqr(work, mmr_col=mmr_col, out_col=out_col, k=k)
        return _remap_output_bounds(
            scaled,
            out_col=out_col,
            output_min=output_min,
            output_max=output_max,
        )
    raise ValueError(f"Unknown scale mode: {mode!r}")
