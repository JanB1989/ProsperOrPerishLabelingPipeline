"""Hash broadcast consistency and raw-material location coverage."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class CoverageReport:
    trade_good: str
    baseline_rows: int
    rows_with_raw_material: int
    scored_rows: int
    missing_productivity: int
    missing_mmr: int
    missing_by_super_region: pl.DataFrame

    @property
    def ok(self) -> bool:
        return self.missing_productivity == 0 and self.missing_mmr == 0


def check_hash_broadcast_consistency(df: pl.DataFrame, *, hash_col: str = "feature_hash", mmr_col: str = "mmr") -> None:
    if hash_col not in df.columns or mmr_col not in df.columns:
        raise ValueError(f"expected columns {hash_col!r} and {mmr_col!r}")
    g = df.group_by(hash_col).agg(pl.col(mmr_col).n_unique().alias("nu"))
    bad = g.filter(pl.col("nu") > 1)
    if bad.height > 0:
        raise ValueError(
            f"feature_hash maps to multiple MMR values ({bad.height} hashes); broadcast is inconsistent"
        )


def check_raw_material_coverage(
    scores: pl.DataFrame,
    baseline: pl.DataFrame,
    trade_good: str,
    *,
    good_col: str = "good",
    location_col: str = "location_tag",
    raw_col: str = "raw_material",
    productivity_col: str = "productivity",
    mmr_col: str = "mmr",
    dealbreaker_col: str | None = None,
    super_region_col: str = "super_region",
    strict: bool = True,
) -> CoverageReport:
    base_rm = baseline.filter(pl.col(raw_col).is_not_null())
    n_rm = int(base_rm.height)
    sc = scores.filter(pl.col(good_col) == trade_good)
    sc_cols = [c for c in (location_col, mmr_col, productivity_col) if c in sc.columns]
    if dealbreaker_col is not None and dealbreaker_col in sc.columns:
        sc_cols.append(dealbreaker_col)
    sc_small = sc.select(sc_cols)
    merged = base_rm.join(sc_small, on=location_col, how="left")
    missing_prod = int(merged.filter(pl.col(productivity_col).is_null()).height)
    mmr_missing_expr = pl.col(mmr_col).is_null()
    if dealbreaker_col is not None and dealbreaker_col in merged.columns:
        mmr_missing_expr = mmr_missing_expr & ~pl.col(dealbreaker_col).fill_null(False)
    missing_mmr = int(merged.filter(mmr_missing_expr).height)
    by_sr = pl.DataFrame(schema={super_region_col: pl.String, "missing": pl.UInt32})
    if missing_prod > 0 or missing_mmr > 0:
        bad = merged.filter(mmr_missing_expr | pl.col(productivity_col).is_null())
        if super_region_col in bad.columns and bad.height > 0:
            by_sr = bad.group_by(super_region_col).len().rename({"len": "missing"})
    rep = CoverageReport(
        trade_good=trade_good,
        baseline_rows=int(baseline.height),
        rows_with_raw_material=n_rm,
        scored_rows=int(sc.height),
        missing_productivity=missing_prod,
        missing_mmr=missing_mmr,
        missing_by_super_region=by_sr,
    )
    if strict and (missing_prod > 0 or missing_mmr > 0):
        raise ValueError(
            f"coverage failed for {trade_good!r}: "
            f"missing_productivity={missing_prod}, missing_mmr={missing_mmr}, "
            f"rows_with_raw_material={n_rm}"
        )
    return rep
