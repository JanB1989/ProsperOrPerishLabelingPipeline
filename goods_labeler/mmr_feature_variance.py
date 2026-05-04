"""Marginal eta-squared / omega-squared and additive OLS drop-one R² for MMR vs baseline features.

Descriptive effect sizes on a per-row frame (e.g. one row per canonical OpenSkill player in
``combos``). Not causal; marginal measures overlap across correlated features.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl


def _ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    if X.size == 0 or X.shape[0] == 0:
        return float("nan")
    y = y.astype(np.float64)
    X = X.astype(np.float64)
    beta, _res, _rank, _s = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    sse = float(np.sum((y - y_hat) ** 2))
    ym = float(np.mean(y))
    sst = float(np.sum((y - ym) ** 2))
    if sst <= 0:
        return float("nan")
    return 1.0 - sse / sst


def marginal_eta_omega_table(
    combos: pl.DataFrame,
    feature_sources: Sequence[str],
    *,
    harbor_step: float,
    mmr_col: str = "mmr",
    harbor_col: str = "natural_harbor_suitability",
) -> pl.DataFrame:
    """One-way marginal effect sizes (eta-squared, omega-squared) per feature vs ``mmr_col``."""
    var_base = combos.filter(pl.col(mmr_col).is_not_null())
    n = var_base.height
    gmean = var_base.select(pl.col(mmr_col).mean()).item()
    ss_tot = var_base.select(((pl.col(mmr_col) - pl.lit(gmean)) ** 2).sum()).item()

    rows: list[dict[str, object]] = []
    for col in feature_sources:
        if col not in var_base.columns:
            continue
        if col == harbor_col:
            inv = 1.0 / harbor_step
            df = var_base.with_columns(
                ((pl.col(col).fill_null(0.0) * inv).round() / inv).alias("_gvar")
            )
            gcol = "_gvar"
        else:
            df = var_base
            gcol = col
        grp = df.group_by(gcol).agg(
            pl.len().alias("n_g"),
            pl.col(mmr_col).mean().alias("y_mean"),
        )
        k = grp.height
        ss_b = grp.select(((pl.col("y_mean") - pl.lit(gmean)) ** 2 * pl.col("n_g")).sum()).item()
        eta2 = (ss_b / ss_tot) if ss_tot and ss_tot > 0 else float("nan")
        ss_w = ss_tot - ss_b
        if n > k and (n - k) > 0:
            ms_w = ss_w / (n - k)
            den = ss_tot + ms_w
            omega2 = ((ss_b - (k - 1) * ms_w) / den) if den != 0 else float("nan")
        else:
            omega2 = float("nan")
        rows.append(
            {
                "feature": col,
                "k_levels": k,
                "n_rows": n,
                "ss_between": ss_b,
                "eta_sq": eta2,
                "omega_sq": omega2,
                "eta": (eta2**0.5) if eta2 == eta2 and eta2 >= 0 else float("nan"),
            }
        )

    return pl.DataFrame(rows).sort("eta_sq", descending=True)


def additive_ols_delta_r2_tables(
    combos: pl.DataFrame,
    feature_sources: Sequence[str],
    *,
    harbor_step: float,
    mmr_col: str = "mmr",
    harbor_col: str = "natural_harbor_suitability",
) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """OLS R² with intercept + one-hot features (reference level dropped); drop-one delta R² per feature."""
    var_base = combos.filter(pl.col(mmr_col).is_not_null())

    enc_exprs: list[pl.Expr] = []
    for c in feature_sources:
        if c not in var_base.columns:
            continue
        if c == harbor_col:
            inv = 1.0 / harbor_step
            enc_exprs.append(
                ((pl.col(c).fill_null(0.0) * inv).round() / inv).cast(pl.Utf8).alias(c)
            )
        else:
            enc_exprs.append(pl.coalesce(pl.col(c).cast(pl.Utf8), pl.lit("__missing__")).alias(c))

    if not enc_exprs:
        return None, None

    enc = var_base.select(enc_exprs)
    dummy_exprs: list[pl.Expr] = [pl.lit(1.0).alias("_intercept")]
    for c in enc.columns:
        levs = enc.get_column(c).unique().sort().to_list()
        if len(levs) <= 1:
            continue
        for j, lev in enumerate(levs[1:]):
            nm = f"dum__{c}__{j}"
            dummy_exprs.append((pl.col(c) == lev).cast(pl.Float64).alias(nm))

    x_df = enc.select(dummy_exprs)
    col_list = list(x_df.columns)
    x_mat = x_df.to_numpy()
    y = var_base.get_column(mmr_col).to_numpy()
    r2_full = _ols_r2(y, x_mat)

    drop_rows: list[dict[str, object]] = []
    for c in enc.columns:
        keep = [
            j
            for j, nm in enumerate(col_list)
            if nm == "_intercept" or not str(nm).startswith(f"dum__{c}__")
        ]
        x_red = x_mat[:, keep]
        r2_minus = _ols_r2(y, x_red)
        drop_rows.append(
            {
                "feature": c,
                "r2_without_feature": r2_minus,
                "delta_r2_vs_full": r2_full - r2_minus,
            }
        )

    summary = pl.DataFrame([{"r2_full": r2_full, "n_cols_design_incl_intercept": x_mat.shape[1]}])
    delta = pl.DataFrame(drop_rows).sort("delta_r2_vs_full", descending=True)
    return summary, delta
