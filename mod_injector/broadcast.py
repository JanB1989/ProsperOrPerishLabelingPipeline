"""Rebuild OpenSkill MMR from ranking runs and broadcast to all locations via ``feature_hash``."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from openskill.models import PlackettLuce

from feature_generation.baseline_parquet import (
    DEALBREAKER_COLUMN,
    DEALBREAKER_PRODUCTIVITY_COLUMN,
    add_feature_hash_to_locations,
)
from feature_generation.config import FeatureGeneratorConfig, load_feature_generator_config
from goods_labeler.canonical_features import feature_canonical_maps_from_frame
from goods_labeler.config import load_labeling_config
from goods_labeler.openskill_rating import mmr_from_rating
from goods_labeler.openskill_state import rebuild_ratings_from_runs

from mod_injector.scaling import ScaleMode, apply_scale


def mask_scores_to_vanilla_raw_good_rows(
    df: pl.DataFrame,
    *,
    trade_good: str,
    enabled: bool,
    raw_col: str = "raw_material",
    productivity_col: str = "productivity",
    dealbreaker_col: str = DEALBREAKER_COLUMN,
) -> pl.DataFrame:
    """Clear OpenSkill outputs on rows that are not dealbreaker-forced and not vanilla ``trade_good``.

    When *enabled*, only locations whose ``raw_material`` matches ``trade_good`` (case-insensitive)
    keep ``mmr`` / ``mu`` / ``sigma`` / ``openskill_player`` / *productivity_col*; dealbreaker rows
    keep forced productivity from :func:`apply_dealbreaker_productivity`.
    """
    if not enabled:
        return df
    tg = (trade_good or "").strip().lower()
    if not tg or raw_col not in df.columns:
        return df
    rm = pl.col(raw_col).cast(pl.String).str.strip_chars().fill_null("").str.to_lowercase()
    vanilla = rm == pl.lit(tg)
    if dealbreaker_col in df.columns:
        keep = pl.col(dealbreaker_col).fill_null(False) | vanilla
    else:
        keep = vanilla
    score_cols = [
        c
        for c in ("mmr", "mu", "sigma", "openskill_player", productivity_col)
        if c in df.columns
    ]
    if not score_cols:
        return df
    return df.with_columns(
        [pl.when(keep).then(pl.col(c)).otherwise(None).alias(c) for c in score_cols]
    )


def keep_scores_for_raw_material_rows(
    df: pl.DataFrame,
    *,
    raw_col: str = "raw_material",
    productivity_col: str = "productivity",
) -> pl.DataFrame:
    """Keep export scores only on locations that have any vanilla raw material."""
    if raw_col not in df.columns:
        return df
    has_raw = pl.col(raw_col).is_not_null()
    score_cols = [
        c
        for c in ("mmr", "mu", "sigma", "openskill_player", productivity_col)
        if c in df.columns
    ]
    if not score_cols:
        return df
    return df.with_columns(
        [pl.when(has_raw).then(pl.col(c)).otherwise(None).alias(c) for c in score_cols]
    )


def apply_dealbreaker_productivity(
    df: pl.DataFrame,
    cfg: FeatureGeneratorConfig,
    *,
    productivity_col: str = "productivity",
    dealbreaker_col: str = DEALBREAKER_COLUMN,
    null_productivity: float | None = None,
) -> pl.DataFrame:
    """Overwrite configured dealbreaker rows with the fixed per-good productivity."""
    if dealbreaker_col not in df.columns or productivity_col not in df.columns:
        return df
    forced = pl.lit(
        float(cfg.dealbreaker_productivity)
        if null_productivity is None
        else float(null_productivity)
    )
    if null_productivity is None and DEALBREAKER_PRODUCTIVITY_COLUMN in df.columns:
        forced = pl.col(DEALBREAKER_PRODUCTIVITY_COLUMN).fill_null(forced)
    return df.with_columns(
        pl.when(pl.col(dealbreaker_col))
        .then(forced)
        .otherwise(pl.col(productivity_col))
        .alias(productivity_col)
    )


def compute_mmr_table(
    evaluator_yaml: Path | str,
    *,
    baseline: pl.DataFrame | None = None,
) -> pl.DataFrame:
    lp = load_labeling_config(evaluator_yaml)
    cfg_path = Path(evaluator_yaml).resolve()
    base = baseline if baseline is not None else pl.read_parquet(lp.baseline_parquet)
    fgc = load_feature_generator_config(cfg_path)
    cols = list(
        dict.fromkeys(
            [
                "location_tag",
                *fgc.source_columns,
                *fgc.dealbreaker_columns,
                *fgc.raw_good_protection_read_columns,
            ]
        )
    )
    sub = base.select([c for c in cols if c in base.columns])
    hashed = add_feature_hash_to_locations(
        sub,
        cfg_path,
        hash_column="feature_hash",
        exclude_dealbreakers=True,
    )
    fc = feature_canonical_maps_from_frame(hashed)
    runs_path = lp.runs_parquet
    runs = pl.read_parquet(runs_path) if runs_path.is_file() else pl.DataFrame()
    model = PlackettLuce()
    ratings = rebuild_ratings_from_runs(
        model,
        runs,
        all_tags=list(fc.canonical_tags),
        normalize_ranking_tags=fc.normalize_ranking_tags,
    )
    allowed = set(fc.canonical_tags)
    ratings = {t: r for t, r in ratings.items() if t in allowed}
    rows: list[dict[str, object]] = []
    for t in sorted(ratings.keys(), key=str):
        r = ratings[t]
        rows.append(
            {
                "openskill_player": str(t),
                "mu": float(r.mu),
                "sigma": float(r.sigma),
                "mmr": mmr_from_rating(r),
            }
        )
    os_df = pl.DataFrame(rows) if rows else pl.DataFrame(schema={"openskill_player": pl.String})
    if os_df.is_empty():
        return pl.DataFrame(
            schema={
                "openskill_player": pl.String,
                "mu": pl.Float64,
                "sigma": pl.Float64,
                "mmr": pl.Float64,
                "feature_hash": pl.UInt64,
            }
        )
    pairs = sorted(fc.hash_to_canonical_tag.items(), key=lambda x: int(x[0]))
    hash_map = pl.DataFrame(
        {
            "feature_hash": pl.Series([int(h) for h, _ in pairs], dtype=pl.UInt64),
            "openskill_player": [t for _, t in pairs],
        }
    )
    out = os_df.join(hash_map, on="openskill_player", how="left")
    if "feature_hash" in out.columns:
        out = out.with_columns(pl.col("feature_hash").cast(pl.UInt64))
    return out


def broadcast_to_locations(
    baseline: pl.DataFrame,
    evaluator_yaml: Path | str,
    mmr_table: pl.DataFrame,
    *,
    extra_baseline_columns: tuple[str, ...] = (
        "raw_material",
        "super_region",
        "area",
        "region",
        "macro_region",
        "province",
    ),
) -> pl.DataFrame:
    cfg_path = Path(evaluator_yaml).resolve()
    fgc = load_feature_generator_config(cfg_path)
    cols = list(
        dict.fromkeys(
            [
                "location_tag",
                *fgc.source_columns,
                *fgc.dealbreaker_columns,
                *fgc.raw_good_protection_read_columns,
            ]
        )
    )
    extras = [c for c in extra_baseline_columns if c in baseline.columns and c not in cols]
    sub = baseline.select([c for c in cols + extras if c in baseline.columns])
    hashed = add_feature_hash_to_locations(
        sub,
        fgc,
        hash_column="feature_hash",
        exclude_dealbreakers=False,
        include_dealbreaker_column=True,
    )
    keep = [
        c
        for c in ("feature_hash", "mmr", "mu", "sigma", "openskill_player")
        if c in mmr_table.columns
    ]
    if not keep:
        return hashed.with_columns(
            pl.lit(None).cast(pl.Float64).alias("mmr"),
            pl.lit(None).cast(pl.Float64).alias("mu"),
            pl.lit(None).cast(pl.Float64).alias("sigma"),
            pl.lit(None).cast(pl.String).alias("openskill_player"),
        )
    mt = mmr_table.select(keep)
    return hashed.join(mt, on="feature_hash", how="left")


def scores_for_good(
    evaluator_yaml: Path | str,
    *,
    baseline_parquet: Path | None = None,
    scale: ScaleMode = "rank_uniform",
    scale_args: dict[str, object] | None = None,
    mmr_mean_center: bool = True,
    null_productivity: float | None = None,
) -> pl.DataFrame:
    lp = load_labeling_config(evaluator_yaml)
    cfg_path = Path(evaluator_yaml).resolve()
    fgc = load_feature_generator_config(cfg_path)
    base_path = baseline_parquet if baseline_parquet is not None else lp.baseline_parquet
    baseline = pl.read_parquet(base_path)
    mmr_table = compute_mmr_table(evaluator_yaml, baseline=baseline)
    broad = broadcast_to_locations(baseline, evaluator_yaml, mmr_table)
    scaled = apply_scale(
        broad,
        mode=scale,
        mmr_col="mmr",
        out_col="productivity",
        mmr_mean_center=mmr_mean_center,
        **(scale_args or {}),
    )
    scaled = apply_dealbreaker_productivity(
        scaled,
        fgc,
        null_productivity=null_productivity,
    )
    scaled = keep_scores_for_raw_material_rows(scaled)
    out = scaled.with_columns(pl.lit(lp.trade_good).alias("good"))
    keep = [
        c
        for c in (
            "location_tag",
            "good",
            "productivity",
            "raw_material",
            "super_region",
            "feature_hash",
            "mmr",
            "mu",
            "sigma",
            "openskill_player",
            DEALBREAKER_COLUMN,
            DEALBREAKER_PRODUCTIVITY_COLUMN,
        )
        if c in out.columns
    ]
    return out.select(keep)
