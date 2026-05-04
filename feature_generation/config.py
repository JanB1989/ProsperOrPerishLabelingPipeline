"""YAML evaluator config: ``location_features`` schema, baseline validation, hash seed."""

from __future__ import annotations

import math
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Union, get_args

import polars as pl
import yaml

DEFAULT_HASH_SEED = 0xA5EEDFEA

_BUCKET_METHODS = frozenset(get_args(Literal["round", "floor"]))
Kind = Literal["categorical", "boolean", "numeric", "identifier"]
_NUMERIC_TRANSFORM_TYPES = frozenset({"bucket", "bin", "passthrough"})


@dataclass(frozen=True)
class NumericBucketSpec:
    """Quantize a numeric column to a fixed step between min and max (nulls replaced first)."""

    step: float
    lo: float
    hi: float
    null_as: float
    method: Literal["round", "floor"] = "round"


@dataclass(frozen=True)
class NumericBinSpec:
    """Bin numeric values with ``edges`` (strictly increasing); N edges give N+1 labels."""

    edges: tuple[float, ...]
    labels: tuple[str, ...]
    null_as: str | None


@dataclass(frozen=True)
class NumericPassthroughSpec:
    """Keep numeric values as-is for hashing / LLM (optional null fill)."""

    null_as: float | None


NumericTransform = Union[NumericBucketSpec, NumericBinSpec, NumericPassthroughSpec]


@dataclass(frozen=True)
class CategoricalSpec:
    """Map raw parquet strings to displayed strings for hashing + prompts."""

    values: dict[str, str]
    null_as: str | None


@dataclass(frozen=True)
class BooleanSpec:
    """Render booleans as strings."""

    true_as: str
    false_as: str
    null_as: str | None


@dataclass(frozen=True)
class LocationFeatureSpec:
    """One parquet column: whether it is used, how it is transformed, optional row drops."""

    column: str
    used: bool
    kind: Kind
    label: str | None
    categorical: CategoricalSpec | None
    boolean: BooleanSpec | None
    numeric: NumericTransform | None
    drop_rows_where_value_in: tuple[Any, ...]
    dealbreaker_values: tuple[Any, ...]


@dataclass(frozen=True)
class DealbreakerRule:
    """One CSV firewall row: all conditions must match; rows are ORed."""

    name: str
    conditions: tuple[tuple[str, str], ...]
    productivity: float | None


@dataclass(frozen=True)
class FeatureGeneratorConfig:
    """All location columns from the baseline (declared order) + hash seed."""

    features: tuple[LocationFeatureSpec, ...]
    hash_seed: int
    # trade_good / protect_existing_raw_good / inject_scores_only_for_vanilla_raw_good: evaluator YAML.
    trade_good: str = "good"
    protect_existing_raw_good: bool = True
    # inject_scores_only_for_vanilla_raw_good: mod inject keeps MMR/productivity only on vanilla rows
    # (raw_material == trade_good) except dealbreaker-forced rows.
    inject_scores_only_for_vanilla_raw_good: bool = True
    dealbreaker_productivity: float = -1.0
    dealbreaker_rules: tuple[DealbreakerRule, ...] = ()

    @property
    def used_specs(self) -> tuple[LocationFeatureSpec, ...]:
        return tuple(f for f in self.features if f.used)

    @property
    def source_columns(self) -> tuple[str, ...]:
        return tuple(s.column for s in self.used_specs)

    @property
    def dealbreaker_columns(self) -> tuple[str, ...]:
        cols = {
            column
            for rule in self.dealbreaker_rules
            for column, _value in rule.conditions
        }
        return tuple(sorted(cols))

    @property
    def raw_good_protection_read_columns(self) -> tuple[str, ...]:
        """Baseline columns needed when ``protect_existing_raw_good`` is enabled."""
        if not self.protect_existing_raw_good:
            return ()
        return ("raw_material",)

    @property
    def feature_labels(self) -> tuple[str, ...]:
        return tuple(str(s.label) for s in self.used_specs)

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        return tuple((s.column, str(s.label)) for s in self.used_specs)

    @property
    def column_buckets(self) -> tuple[tuple[str, NumericBucketSpec], ...]:
        """Legacy surface: numeric ``bucket`` transforms only (tests may tweak harbor step)."""
        out: list[tuple[str, NumericBucketSpec]] = []
        for s in self.used_specs:
            if s.kind == "numeric" and isinstance(s.numeric, NumericBucketSpec):
                out.append((s.column, s.numeric))
        return tuple(sorted(out, key=lambda x: x[0]))

    def bucket_for(self, source_column: str) -> NumericBucketSpec | None:
        for name, spec in self.column_buckets:
            if name == source_column:
                return spec
        return None

    def numeric_bucket_spec_for_column(self, column: str) -> NumericBucketSpec | None:
        """Return bucket spec for ``column`` if it is numeric with a bucket transform.

        Scans all declared features (including ``used: false``), unlike :meth:`bucket_for`.
        """
        for spec in self.features:
            if spec.column != column:
                continue
            if spec.kind == "numeric" and isinstance(spec.numeric, NumericBucketSpec):
                return spec.numeric
            return None
        return None


# Back-compat alias for external code
ColumnBucketSpec = NumericBucketSpec


def used_source_column_names(
    path: Path | str,
    *,
    baseline_parquet: Path | str | None = None,
) -> tuple[str, ...]:
    """Baseline column order for ``location_features`` with ``used: true``.

    Uses only the baseline schema (no full table load) and does not read
    ``dealbreakers.csv``, so it is safe before that file exists.
    """
    p = Path(path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at top level in {p}")
    lf = raw.get("location_features") or raw.get("locationFeatures")
    if not isinstance(lf, dict) or not lf:
        raise ValueError(f"{p}: 'location_features' must be a non-empty mapping")

    bp = baseline_parquet
    if bp is None:
        bp = _resolve_baseline_parquet(p, raw)
    else:
        bp = Path(bp).expanduser().resolve()
    if not bp.is_file():
        raise FileNotFoundError(f"baseline_parquet not found: {bp}")

    ordered = list(pl.scan_parquet(bp).collect_schema().names())
    parquet_cols = set(ordered)
    config_cols = set(lf.keys())
    missing_in_config = sorted(parquet_cols - config_cols)
    if missing_in_config:
        raise ValueError(
            f"{p}: location_features missing keys for parquet columns: {missing_in_config}"
        )
    extra_in_config = sorted(config_cols - parquet_cols)
    if extra_in_config:
        raise ValueError(
            f"{p}: location_features has keys not in baseline parquet: {extra_in_config}"
        )

    out: list[str] = []
    for col in ordered:
        block = lf[col]
        if isinstance(block, dict) and block.get("used") is True:
            out.append(col)
    return tuple(out)


def load_feature_generator_config(
    path: Path | str,
    *,
    baseline_parquet: Path | str | None = None,
) -> FeatureGeneratorConfig:
    """Parse ``location_features`` from YAML and validate against the baseline parquet."""
    p = Path(path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at top level in {p}")

    seed = raw.get("hash_seed", raw.get("hashSeed", DEFAULT_HASH_SEED))
    if not isinstance(seed, int):
        raise TypeError(f"hash_seed must be int, got {type(seed).__name__}")
    dealbreaker_productivity = float(
        raw.get(
            "dealbreaker_productivity",
            raw.get("dealbreakerProductivity", raw.get("dealbreaker_modifier_value", -1.0)),
        )
    )
    if not math.isfinite(dealbreaker_productivity):
        raise ValueError(f"{p}: dealbreaker_productivity must be finite")

    tg = str(raw.get("trade_good", raw.get("tradeGood", "good"))).strip()
    if not tg:
        tg = "good"
    if "protect_existing_raw_good" in raw or "protectExistingRawGood" in raw:
        pr = raw.get("protect_existing_raw_good", raw.get("protectExistingRawGood"))
        if isinstance(pr, str):
            s = pr.strip().lower()
            protect_existing_raw_good = s not in {"0", "false", "no", "off", ""}
        else:
            protect_existing_raw_good = bool(pr)
    else:
        protect_existing_raw_good = True

    if "inject_scores_only_for_vanilla_raw_good" in raw or "injectScoresOnlyForVanillaRawGood" in raw:
        ir = raw.get(
            "inject_scores_only_for_vanilla_raw_good",
            raw.get("injectScoresOnlyForVanillaRawGood"),
        )
        if isinstance(ir, str):
            si = ir.strip().lower()
            inject_scores_only_for_vanilla_raw_good = si not in {"0", "false", "no", "off", ""}
        else:
            inject_scores_only_for_vanilla_raw_good = bool(ir)
    else:
        inject_scores_only_for_vanilla_raw_good = True

    lf = raw.get("location_features") or raw.get("locationFeatures")
    if not isinstance(lf, dict) or not lf:
        raise ValueError(f"{p}: 'location_features' must be a non-empty mapping")

    bp = baseline_parquet
    if bp is None:
        bp = _resolve_baseline_parquet(p, raw)
    else:
        bp = Path(bp).expanduser().resolve()

    if not bp.is_file():
        raise FileNotFoundError(f"baseline_parquet for config validation not found: {bp}")

    schema_df = pl.read_parquet(bp)
    parquet_cols = set(schema_df.columns)
    config_cols = set(lf.keys())

    missing_in_config = sorted(parquet_cols - config_cols)
    if missing_in_config:
        raise ValueError(
            f"{p}: location_features missing keys for parquet columns: {missing_in_config}"
        )
    extra_in_config = sorted(config_cols - parquet_cols)
    if extra_in_config:
        raise ValueError(
            f"{p}: location_features has keys not in baseline parquet: {extra_in_config}"
        )

    features: list[LocationFeatureSpec] = []
    for col in schema_df.columns:
        block = lf.get(col)
        if not isinstance(block, dict):
            raise TypeError(f"{p}: location_features[{col!r}] must be a mapping")
        spec = _parse_location_feature(col, block, schema_df[col], path=p)
        features.append(spec)

    rules = _load_dealbreaker_rules(p, raw, schema_df.columns)

    return FeatureGeneratorConfig(
        features=tuple(features),
        hash_seed=seed,
        trade_good=tg,
        protect_existing_raw_good=protect_existing_raw_good,
        inject_scores_only_for_vanilla_raw_good=inject_scores_only_for_vanilla_raw_good,
        dealbreaker_productivity=dealbreaker_productivity,
        dealbreaker_rules=rules,
    )


def _resolve_baseline_parquet(config_path: Path, raw: dict[str, Any]) -> Path:
    base = config_path.parent
    bq = raw.get("baseline_parquet") or raw.get("baselineParquet")
    if bq is None or not str(bq).strip():
        bq = "../../base_data/locations_with_raw_material.parquet"
    path = Path(str(bq).strip())
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _resolve_dealbreaker_csv(config_path: Path, raw: dict[str, Any]) -> Path | None:
    val = raw.get("dealbreaker_rules_csv") or raw.get("dealbreakerRulesCsv")
    if val is None or not str(val).strip():
        default = config_path.parent / "dealbreakers.csv"
        return default.resolve() if default.is_file() else None
    path = Path(str(val).strip())
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


_DEALBREAKER_META_COLUMNS = frozenset({"name", "enabled", "comment"})


def _load_dealbreaker_rules(
    config_path: Path,
    raw: dict[str, Any],
    baseline_columns: list[str],
) -> tuple[DealbreakerRule, ...]:
    path = _resolve_dealbreaker_csv(config_path, raw)
    if path is None:
        return ()
    if not path.is_file():
        raise FileNotFoundError(f"{config_path}: dealbreaker_rules_csv not found: {path}")
    allowed = set(baseline_columns) | _DEALBREAKER_META_COLUMNS
    rules: list[DealbreakerRule] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return ()
        unknown = sorted(set(reader.fieldnames) - allowed)
        if unknown:
            raise ValueError(f"{path}: unknown dealbreaker CSV columns: {unknown}")
        for i, row in enumerate(reader, start=2):
            if not _as_bool(row.get("enabled", "true")):
                continue
            conditions: list[tuple[str, str]] = []
            for col in baseline_columns:
                cell = row.get(col)
                if cell is None or not str(cell).strip():
                    continue
                conditions.append((col, str(cell).strip()))
            if not conditions:
                continue
            name = str(row.get("name") or f"row_{i}").strip() or f"row_{i}"
            rules.append(
                DealbreakerRule(
                    name=name,
                    conditions=tuple(conditions),
                    productivity=None,
                )
            )
    return tuple(rules)


def _parse_location_feature(
    column: str,
    block: dict[str, Any],
    series: pl.Series,
    *,
    path: Path,
) -> LocationFeatureSpec:
    used_raw = block.get("used")
    if not isinstance(used_raw, bool):
        raise TypeError(f"{path}: location_features[{column}].used must be bool")

    kind = block.get("kind")
    if kind not in get_args(Kind):
        raise ValueError(
            f"{path}: location_features[{column}].kind must be one of {list(get_args(Kind))}"
        )
    kind_t: Kind = kind  # type: ignore[assignment]

    if used_raw and kind_t == "identifier":
        raise ValueError(f"{path}: location_features[{column}] cannot use identifier with used: true")

    label_raw = block.get("label")
    label = None if label_raw is None else str(label_raw).strip() or None
    if used_raw and not label:
        raise ValueError(f"{path}: location_features[{column}] has used: true but missing label")

    if not used_raw and label_raw is not None and not label:
        label = None

    drop_raw = block.get("drop_rows_where_value_in") or block.get("dropRowsWhereValueIn") or []
    if not isinstance(drop_raw, list):
        raise TypeError(f"{path}: location_features[{column}].drop_rows_where_value_in must be a list")
    drop_tuple = tuple(drop_raw)

    dealbreaker_raw = block.get("dealbreaker_values") or block.get("dealbreakerValues") or []
    if not isinstance(dealbreaker_raw, list):
        raise TypeError(f"{path}: location_features[{column}].dealbreaker_values must be a list")
    if dealbreaker_raw and not used_raw:
        raise ValueError(
            f"{path}: location_features[{column}].dealbreaker_values requires used: true "
            "so dealbreakers match post-transform feature values"
        )
    dealbreaker_tuple = tuple(dealbreaker_raw)

    dtype = series.dtype
    _validate_kind_matches_dtype(path, column, kind_t, dtype)

    categorical: CategoricalSpec | None = None
    boolean: BooleanSpec | None = None
    numeric: NumericTransform | None = None

    if kind_t == "categorical":
        val_block = block.get("values")
        cat_null = block.get("null_as")
        if val_block is not None and not isinstance(val_block, dict):
            raise TypeError(f"{path}: location_features[{column}].values must be a mapping or null")
        raw_map, inline_dealbreakers = _parse_categorical_values(
            val_block or {},
            path=path,
            column=column,
        )
        null_as = None if cat_null is None else str(cat_null)
        if inline_dealbreakers and not used_raw:
            raise ValueError(
                f"{path}: location_features[{column}].values inline dealbreakers "
                "require used: true so dealbreakers match post-transform feature values"
            )
        dealbreaker_tuple = (*dealbreaker_tuple, *inline_dealbreakers)

        if used_raw:
            if not raw_map:
                raise ValueError(f"{path}: location_features[{column}]: used categorical requires values:")
            uniq = series.drop_nulls().unique()
            observed = {str(x) for x in uniq.to_list()}
            mapped_keys = set(raw_map.keys())
            missing_keys = sorted(observed - mapped_keys)
            if missing_keys:
                raise ValueError(
                    f"{path}: location_features[{column}].values missing keys for observed "
                    f"non-null values: {missing_keys[:30]}{'...' if len(missing_keys) > 30 else ''}"
                )
            extra_keys = sorted(mapped_keys - observed)
            if extra_keys:
                raise ValueError(
                    f"{path}: location_features[{column}].values has keys not present in parquet: "
                    f"{extra_keys[:20]}{'...' if len(extra_keys) > 20 else ''}"
                )
            if series.null_count() > 0 and null_as is None:
                raise ValueError(
                    f"{path}: location_features[{column}]: nulls present; set null_as or fill parquet"
                )
        categorical = CategoricalSpec(values=raw_map, null_as=null_as)
        if dealbreaker_tuple:
            allowed = set(raw_map.values())
            if null_as is not None:
                allowed.add(null_as)
            _validate_dealbreakers_in_allowed_values(
                path, column, dealbreaker_tuple, allowed
            )

    elif kind_t == "boolean":
        ta = block.get("true_as")
        fa = block.get("false_as")
        bn = block.get("null_as")
        true_label, true_dealbreaker = _parse_labeled_value(
            ta,
            path=path,
            column=column,
            key="true_as",
        )
        false_label, false_dealbreaker = _parse_labeled_value(
            fa,
            path=path,
            column=column,
            key="false_as",
        )
        if true_dealbreaker or false_dealbreaker:
            if not used_raw:
                raise ValueError(
                    f"{path}: location_features[{column}] inline boolean dealbreakers "
                    "require used: true so dealbreakers match post-transform feature values"
                )
            dealbreaker_tuple = (
                *dealbreaker_tuple,
                *((true_label,) if true_dealbreaker and true_label is not None else ()),
                *((false_label,) if false_dealbreaker and false_label is not None else ()),
            )
        if used_raw:
            if true_label is None or false_label is None:
                raise ValueError(
                    f"{path}: location_features[{column}]: used boolean requires true_as and false_as"
                )
            boolean = BooleanSpec(
                true_as=true_label,
                false_as=false_label,
                null_as=None if bn is None else str(bn),
            )
            if series.null_count() > 0 and bn is None:
                raise ValueError(
                    f"{path}: location_features[{column}] has null booleans; set null_as or fix parquet"
                )
        else:
            boolean = None
        if dealbreaker_tuple and boolean is not None:
            allowed = {boolean.true_as, boolean.false_as}
            if boolean.null_as is not None:
                allowed.add(boolean.null_as)
            _validate_dealbreakers_in_allowed_values(
                path, column, dealbreaker_tuple, allowed
            )

    elif kind_t == "numeric":
        tf = block.get("transform")
        if used_raw:
            if not isinstance(tf, dict):
                raise ValueError(f"{path}: location_features[{column}]: used numeric requires transform:")
            numeric = _parse_numeric_transform(tf, path=path, column=column)
        elif isinstance(tf, dict):
            numeric = _parse_numeric_transform(tf, path=path, column=column)
        if dealbreaker_tuple and isinstance(numeric, NumericBinSpec):
            allowed = set(numeric.labels)
            if numeric.null_as is not None:
                allowed.add(numeric.null_as)
            _validate_dealbreakers_in_allowed_values(
                path, column, dealbreaker_tuple, allowed
            )

    elif kind_t == "identifier":
        if block.get("values") or block.get("transform") or block.get("true_as"):
            raise ValueError(
                f"{path}: location_features[{column}]: identifier must not define values/transform/boolean keys"
            )

    if (
        used_raw
        and kind_t == "numeric"
        and isinstance(numeric, NumericBinSpec)
        and series.null_count() > 0
        and numeric.null_as is None
    ):
        raise ValueError(
            f"{path}: location_features[{column}]: numeric bin transform has nulls; set transform.null_as"
        )

    return LocationFeatureSpec(
        column=column,
        used=used_raw,
        kind=kind_t,
        label=label,
        categorical=categorical,
        boolean=boolean,
        numeric=numeric,
        drop_rows_where_value_in=drop_tuple,
        dealbreaker_values=dealbreaker_tuple,
    )


def _validate_dealbreakers_in_allowed_values(
    path: Path,
    column: str,
    dealbreaker_values: tuple[Any, ...],
    allowed: set[str],
) -> None:
    missing = sorted({str(x) for x in dealbreaker_values} - allowed)
    if missing:
        raise ValueError(
            f"{path}: location_features[{column}].dealbreaker_values must use "
            f"post-transform values from this feature; unknown: {missing}"
        )


def _parse_categorical_values(
    raw: dict[Any, Any],
    *,
    path: Path,
    column: str,
) -> tuple[dict[str, str], tuple[str, ...]]:
    values: dict[str, str] = {}
    dealbreakers: list[str] = []
    for key, item in raw.items():
        raw_key = str(key)
        if isinstance(item, dict):
            label_raw = item.get("label", item.get("display", item.get("value")))
            if label_raw is None:
                raise ValueError(
                    f"{path}: location_features[{column}].values[{raw_key!r}] "
                    "object must define label, display, or value"
                )
            label = str(label_raw)
            if _as_bool(item.get("dealbreaker", False)):
                dealbreakers.append(label)
        else:
            label = str(item)
        values[raw_key] = label
    return values, tuple(dealbreakers)


def _parse_labeled_value(
    raw: Any,
    *,
    path: Path,
    column: str,
    key: str,
) -> tuple[str | None, bool]:
    if raw is None:
        return None, False
    if not isinstance(raw, dict):
        return str(raw), False
    label_raw = raw.get("label", raw.get("display", raw.get("value")))
    if label_raw is None:
        raise ValueError(
            f"{path}: location_features[{column}].{key} object must define "
            "label, display, or value"
        )
    return str(label_raw), _as_bool(raw.get("dealbreaker", False))


def _as_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _validate_kind_matches_dtype(p: Path, column: str, kind: Kind, dtype: pl.DataType) -> None:
    if kind == "boolean":
        if dtype != pl.Boolean:
            raise ValueError(f"{p}: column {column} dtype is {dtype}, expected Boolean for kind boolean")
        return
    if kind == "numeric":
        if dtype not in _NUMERIC_DTYPES:
            raise ValueError(f"{p}: column {column} dtype is {dtype}, expected numeric types for kind numeric")
        return
    if kind == "identifier":
        if dtype not in _IDENTIFIER_DTYPES:
            raise ValueError(
                f"{p}: column {column} dtype is {dtype}, expected string or integer for kind identifier"
            )
        return
    if kind == "categorical":
        if dtype not in _STRINGLIKE_DTYPES:
            raise ValueError(
                f"{p}: column {column} dtype is {dtype}, expected string-like type for kind categorical"
            )


_NUMERIC_DTYPES = frozenset(
    {
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
    }
)
_STRINGLIKE_DTYPES = frozenset({pl.Utf8, pl.String, pl.Categorical, pl.Enum})
_IDENTIFIER_DTYPES = _STRINGLIKE_DTYPES | _NUMERIC_DTYPES


def _parse_numeric_transform(raw: dict[str, Any], *, path: Path, column: str) -> NumericTransform:
    t = raw.get("type", "bucket")
    if str(t).lower() not in _NUMERIC_TRANSFORM_TYPES:
        raise ValueError(
            f"{path}: location_features[{column}].transform.type must be one of "
            f"{sorted(_NUMERIC_TRANSFORM_TYPES)}"
        )
    t_lower = str(t).lower()
    if t_lower == "bucket":
        step_any = raw.get("step")
        if step_any is None:
            raise ValueError(f"{path}: location_features[{column}].transform missing 'step'")
        step_f = float(step_any)
        if not math.isfinite(step_f) or step_f <= 0:
            raise ValueError(f"{path}: location_features[{column}].transform.step must be finite and > 0")
        lo = float(raw.get("min", raw.get("lo", 0.0)))
        hi = float(raw.get("max", raw.get("hi", 1.0)))
        null_as = float(raw.get("null_as", raw.get("null_value", 0.0)))
        method = str(raw.get("method", "round")).lower()
        if method not in _BUCKET_METHODS:
            raise ValueError(
                f"{path}: location_features[{column}].transform.method must be one of "
                f"{sorted(_BUCKET_METHODS)}"
            )
        if lo >= hi:
            raise ValueError(
                f"{path}: location_features[{column}].transform: require min < max, got {lo} and {hi}"
            )
        return NumericBucketSpec(step=step_f, lo=lo, hi=hi, null_as=null_as, method=method)  # type: ignore[arg-type]

    if t_lower == "passthrough":
        na = raw.get("null_as")
        return NumericPassthroughSpec(null_as=None if na is None else float(na))

    # bin
    edges_raw = raw.get("edges")
    labels_raw = raw.get("labels")
    null_bin = raw.get("null_as")
    if not isinstance(edges_raw, list) or len(edges_raw) < 1:
        raise ValueError(f"{path}: location_features[{column}].transform.edges must be a non-empty list")
    edges: list[float] = []
    for i, e in enumerate(edges_raw):
        try:
            edges.append(float(e))
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{path}: location_features[{column}].transform.edges[{i}] must be numeric"
            ) from exc
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            raise ValueError(f"{path}: location_features[{column}].transform.edges must be strictly increasing")
    labels: list[str] = []
    if isinstance(labels_raw, list) and labels_raw:
        labels = [str(x) for x in labels_raw]
    if len(labels) != len(edges) + 1:
        raise ValueError(
            f"{path}: location_features[{column}].transform.labels must have len(edges)+1 entries "
            f"(got {len(labels)} labels for {len(edges)} edges)"
        )
    return NumericBinSpec(
        edges=tuple(edges),
        labels=tuple(labels),
        null_as=None if null_bin is None else str(null_bin),
    )


def _bucket_expr(col: pl.Expr, spec: NumericBucketSpec) -> pl.Expr:
    x = col.fill_null(spec.null_as)
    inv = 1.0 / spec.step
    if spec.method == "round":
        y = (x * inv).round() / inv
    else:
        y = (x * inv).floor() / inv
    return y.clip(spec.lo, spec.hi)
