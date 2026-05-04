"""Unique-row feature table from baseline parquet + evaluator config."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import (
    DealbreakerRule,
    FeatureGeneratorConfig,
    LocationFeatureSpec,
    NumericBinSpec,
    NumericBucketSpec,
    NumericPassthroughSpec,
    _bucket_expr as bucket_expr,
    load_feature_generator_config,
)

DEALBREAKER_COLUMN = "is_dealbreaker"
DEALBREAKER_PRODUCTIVITY_COLUMN = "dealbreaker_productivity"


def _apply_row_drops(df: pl.DataFrame, cfg: FeatureGeneratorConfig) -> pl.DataFrame:
    """Remove rows where any configured column value is in that column's drop list."""
    out = df
    for spec in cfg.features:
        if not spec.drop_rows_where_value_in:
            continue
        vals = list(spec.drop_rows_where_value_in)
        out = out.filter(~pl.col(spec.column).is_in(vals))
    return out


def _transform_expr(spec: LocationFeatureSpec) -> pl.Expr:
    """Expression that replaces one source column with its post-transform value (hash + LLM)."""
    name = spec.column
    col = pl.col(name)

    if spec.kind == "categorical":
        if spec.categorical is None:
            raise ValueError(f"{name}: missing categorical spec")
        m = spec.categorical.values
        na = spec.categorical.null_as
        c = col.cast(pl.String)
        if na is not None:
            return (
                pl.when(c.is_null()).then(pl.lit(na)).otherwise(c.replace_strict(m)).alias(name)
            )
        return c.replace_strict(m).alias(name)

    if spec.kind == "boolean":
        if spec.boolean is None:
            raise ValueError(f"{name}: missing boolean spec")
        b = spec.boolean
        if b.null_as is None:
            return (
                pl.when(col).then(pl.lit(b.true_as)).otherwise(pl.lit(b.false_as)).alias(name)
            )
        return (
            pl.when(col.is_null())
            .then(pl.lit(b.null_as))
            .when(col)
            .then(pl.lit(b.true_as))
            .otherwise(pl.lit(b.false_as))
            .alias(name)
        )

    if spec.kind == "numeric":
        if spec.numeric is None:
            raise ValueError(f"{name}: missing numeric transform")
        nt = spec.numeric
        if isinstance(nt, NumericBucketSpec):
            return bucket_expr(col, nt).alias(name)
        if isinstance(nt, NumericPassthroughSpec):
            if nt.null_as is None:
                return col.alias(name)
            return col.fill_null(nt.null_as).alias(name)
        if isinstance(nt, NumericBinSpec):
            edges = list(nt.edges)
            labels = list(nt.labels)
            cut = col.cut(edges, labels=labels).cast(pl.String)
            if nt.null_as is None:
                return cut.alias(name)
            return (
                pl.when(col.is_null())
                .then(pl.lit(nt.null_as))
                .otherwise(cut)
                .alias(name)
            )

    raise ValueError(f"{name}: unsupported kind for transform: {spec.kind}")


def _transform_exprs(cfg: FeatureGeneratorConfig) -> list[pl.Expr]:
    return [_transform_expr(s) for s in cfg.used_specs]


def _existing_raw_good_match_expr(cfg: FeatureGeneratorConfig) -> pl.Expr:
    """True when baseline ``raw_material`` equals this evaluator's ``trade_good`` (case-insensitive)."""
    if not cfg.protect_existing_raw_good:
        return pl.lit(False)
    tg = (cfg.trade_good or "").strip().lower()
    if not tg:
        return pl.lit(False)
    rm = (
        pl.col("raw_material")
        .cast(pl.String)
        .str.strip_chars()
        .fill_null("")
        .str.to_lowercase()
    )
    return rm == pl.lit(tg)


def dealbreaker_base_mask_expr(cfg: FeatureGeneratorConfig) -> pl.Expr:
    """True when dealbreaker rules / inline values match, **before** ``protect_existing_raw_good``."""
    expr: pl.Expr | None = None
    for spec in cfg.used_specs:
        if not spec.dealbreaker_values:
            continue
        part = pl.col(spec.column).is_in(list(spec.dealbreaker_values))
        expr = part if expr is None else (expr | part)
    for rule in cfg.dealbreaker_rules:
        part = _dealbreaker_rule_expr(cfg, rule)
        expr = part if expr is None else (expr | part)
    return expr if expr is not None else pl.lit(False)


def _dealbreaker_mask_expr(cfg: FeatureGeneratorConfig) -> pl.Expr:
    base = dealbreaker_base_mask_expr(cfg)
    if not cfg.protect_existing_raw_good:
        return base
    return base & ~_existing_raw_good_match_expr(cfg)


def _dealbreaker_productivity_expr(cfg: FeatureGeneratorConfig) -> pl.Expr:
    expr: pl.Expr = pl.lit(None).cast(pl.Float64)
    for rule in reversed(cfg.dealbreaker_rules):
        if rule.productivity is None:
            continue
        expr = (
            pl.when(_dealbreaker_rule_expr(cfg, rule))
            .then(pl.lit(rule.productivity))
            .otherwise(expr)
        )
    return expr


def _dealbreaker_rule_expr(cfg: FeatureGeneratorConfig, rule: DealbreakerRule) -> pl.Expr:
    by_col = {s.column: s for s in cfg.features}
    expr: pl.Expr | None = None
    for column, raw_value in rule.conditions:
        spec = by_col[column]
        values = _condition_values_for_spec(spec, raw_value)
        part = pl.col(column).cast(pl.String).str.to_lowercase().is_in(
            [v.lower() for v in values]
        )
        expr = part if expr is None else (expr & part)
    return expr if expr is not None else pl.lit(False)


def _condition_values_for_spec(spec: LocationFeatureSpec, raw_value: str) -> tuple[str, ...]:
    vals = tuple(v.strip() for v in raw_value.split("|") if v.strip())
    if not vals:
        return ("",)
    out: list[str] = []
    for val in vals:
        out.extend(_one_condition_values_for_spec(spec, val))
    return tuple(dict.fromkeys(out))


def _one_condition_values_for_spec(spec: LocationFeatureSpec, value: str) -> tuple[str, ...]:
    low = value.strip().lower()
    if spec.used and spec.kind == "boolean" and spec.boolean is not None:
        if low in {"true", "1", "yes", spec.boolean.true_as.lower()}:
            return (spec.boolean.true_as,)
        if low in {"false", "0", "no", spec.boolean.false_as.lower()}:
            return (spec.boolean.false_as,)
    if spec.used and spec.kind == "categorical" and spec.categorical is not None:
        mapped = spec.categorical.values.get(value)
        if mapped is not None:
            return (mapped,)
    return (value,)


def _apply_transforms_hash_and_dealbreakers(
    df: pl.DataFrame,
    cfg: FeatureGeneratorConfig,
    *,
    hash_column: str,
    exclude_dealbreakers: bool,
    include_dealbreaker_column: bool,
) -> pl.DataFrame:
    subset = list(cfg.source_columns)
    work = _apply_row_drops(df, cfg).with_columns(_transform_exprs(cfg))
    internal_dealbreaker_col = "__pop_is_dealbreaker"
    needs_dealbreaker = exclude_dealbreakers or include_dealbreaker_column
    if needs_dealbreaker:
        columns = [_dealbreaker_mask_expr(cfg).alias(internal_dealbreaker_col)]
        if include_dealbreaker_column:
            columns.append(
                _dealbreaker_productivity_expr(cfg).alias(DEALBREAKER_PRODUCTIVITY_COLUMN)
            )
        work = work.with_columns(columns)
        if exclude_dealbreakers:
            work = work.filter(~pl.col(internal_dealbreaker_col))
    work = work.with_columns(pl.struct(subset).hash(seed=cfg.hash_seed).alias(hash_column))
    if include_dealbreaker_column and internal_dealbreaker_col in work.columns:
        work = work.rename({internal_dealbreaker_col: DEALBREAKER_COLUMN})
    elif internal_dealbreaker_col in work.columns:
        work = work.drop(internal_dealbreaker_col)
    return work


def add_feature_hash_to_locations(
    df: pl.DataFrame,
    config: Path | str | FeatureGeneratorConfig,
    *,
    hash_column: str = "feature_hash",
    exclude_dealbreakers: bool = False,
    include_dealbreaker_column: bool = False,
) -> pl.DataFrame:
    """Apply transforms and ``feature_hash`` like :func:`build_unique_feature_frame`.

    All columns are kept; used feature columns are overwritten with transformed values,
    then ``hash_column`` is appended. Pass ``exclude_dealbreakers=True`` for labeler
    pools that should skip combinations fixed by config.
    """
    cfg = config if isinstance(config, FeatureGeneratorConfig) else load_feature_generator_config(
        config
    )
    if cfg.protect_existing_raw_good and (exclude_dealbreakers or include_dealbreaker_column):
        for c in cfg.raw_good_protection_read_columns:
            if c not in df.columns:
                raise ValueError(
                    f"DataFrame missing column {c!r} required for protect_existing_raw_good. "
                    f"Available: {df.columns}"
                )
    missing = [c for c in cfg.source_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame missing columns required by config: {missing}. Available: {df.columns}"
        )
    drop_missing = [
        s.column
        for s in cfg.features
        if s.drop_rows_where_value_in and s.column not in df.columns
    ]
    if drop_missing:
        raise ValueError(f"DataFrame missing columns for row drops: {drop_missing}")
    rule_columns = {
        column
        for rule in cfg.dealbreaker_rules
        for column, _value in rule.conditions
    }
    rule_missing = sorted(c for c in rule_columns if c not in df.columns)
    if rule_missing:
        raise ValueError(f"DataFrame missing columns for dealbreaker rules: {rule_missing}")

    return _apply_transforms_hash_and_dealbreakers(
        df,
        cfg,
        hash_column=hash_column,
        exclude_dealbreakers=exclude_dealbreakers,
        include_dealbreaker_column=include_dealbreaker_column,
    )


def build_unique_feature_frame(
    parquet_path: Path | str,
    config: Path | str | FeatureGeneratorConfig,
    *,
    hash_column: str = "feature_hash",
    exclude_dealbreakers: bool = True,
) -> pl.DataFrame:
    """Select used columns from parquet, unique transformed rows, seeded hash, rename to labels.

    Transforms run before hashing so the struct encodes post-transform values (same as
    :func:`add_feature_hash_to_locations`). Rows are sorted lexicographically by source
    columns for stable order.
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
    drop_missing = [
        s.column
        for s in cfg.features
        if s.drop_rows_where_value_in and s.column not in df.columns
    ]
    if drop_missing:
        raise ValueError(f"{pq}: missing columns for row drops: {drop_missing}")
    rule_columns = {
        column
        for rule in cfg.dealbreaker_rules
        for column, _value in rule.conditions
    }
    rule_missing = sorted(c for c in rule_columns if c not in df.columns)
    if rule_missing:
        raise ValueError(f"{pq}: missing columns for dealbreaker rules: {rule_missing}")

    subset = list(cfg.source_columns)
    out = _apply_transforms_hash_and_dealbreakers(
        df,
        cfg,
        hash_column=hash_column,
        exclude_dealbreakers=exclude_dealbreakers,
        include_dealbreaker_column=False,
    ).select([*subset, hash_column])
    out = out.unique().sort(subset)
    rename = dict(cfg.pairs)
    out = out.rename(rename)
    label_cols = list(cfg.feature_labels)
    return out.select([hash_column, *label_cols])
