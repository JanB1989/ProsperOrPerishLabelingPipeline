"""Unique-row feature table from baseline parquet + evaluator config."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import ColumnBucketSpec, FeatureGeneratorConfig, load_feature_generator_config


def _bucketed_column_exprs(cfg: FeatureGeneratorConfig) -> list[pl.Expr]:
    """Expressions that replace each source column with the same values used for hashing."""
    exprs: list[pl.Expr] = []
    for name in cfg.source_columns:
        b = cfg.bucket_for(name)
        if b is not None:
            exprs.append(_bucket_expr(pl.col(name), b).alias(name))
        else:
            exprs.append(pl.col(name))
    return exprs


def _bucket_expr(col: pl.Expr, spec: ColumnBucketSpec) -> pl.Expr:
    x = col.fill_null(spec.null_as)
    inv = 1.0 / spec.step
    if spec.method == "round":
        y = (x * inv).round() / inv
    else:
        y = (x * inv).floor() / inv
    return y.clip(spec.lo, spec.hi)


def add_feature_hash_to_locations(
    df: pl.DataFrame,
    config: Path | str | FeatureGeneratorConfig,
    *,
    hash_column: str = "feature_hash",
) -> pl.DataFrame:
    """Apply the same bucketing and ``feature_hash`` as :func:`build_unique_feature_frame`.

    All columns of ``df`` are kept; feature source columns are overwritten with bucketed
    values where configured, then ``hash_column`` is appended. Use this key to join the
    unique feature table back onto every location row.
    """
    cfg = config if isinstance(config, FeatureGeneratorConfig) else load_feature_generator_config(
        config
    )
    missing = [c for c in cfg.source_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame missing columns required by config: {missing}. Available: {df.columns}"
        )
    subset = list(cfg.source_columns)
    out = df.with_columns(_bucketed_column_exprs(cfg)).with_columns(
        pl.struct(subset).hash(seed=cfg.hash_seed).alias(hash_column)
    )
    return out


def build_unique_feature_frame(
    parquet_path: Path | str,
    config: Path | str | FeatureGeneratorConfig,
    *,
    hash_column: str = "feature_hash",
) -> pl.DataFrame:
    """Select configured columns from parquet, unique rows, seeded hash, rename to labels.

    Bucketing (see ``column_bucketing`` in YAML) runs **before** hashing, so the struct
    encodes bucketed values: fewer distinct combinations than raw floats, and the same
    hash as :func:`add_feature_hash_to_locations` on those columns.

    Rows are sorted lexicographically by the source columns so the table order is stable.
    ``feature_hash`` is ``UInt64`` from ``pl.struct(...).hash``; identical feature
    combinations always yield the same hash for a given ``hash_seed``.
    """
    cfg = config if isinstance(config, FeatureGeneratorConfig) else load_feature_generator_config(
        config
    )
    pq = Path(parquet_path)
    df = pl.read_parquet(pq)
    missing = [c for c in cfg.source_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{pq}: baseline parquet missing columns required by config: {missing}. "
            f"Available: {df.columns}"
        )
    subset = list(cfg.source_columns)
    out = df.select(_bucketed_column_exprs(cfg)).unique().sort(subset)
    out = out.with_columns(
        pl.struct(subset).hash(seed=cfg.hash_seed).alias(hash_column)
    )
    rename = dict(cfg.pairs)
    out = out.rename(rename)
    label_cols = list(cfg.feature_labels)
    return out.select([hash_column, *label_cols])
