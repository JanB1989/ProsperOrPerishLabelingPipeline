"""YAML evaluator config: feature column list and hash seed."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

DEFAULT_HASH_SEED = 0xA5EEDFEA

_BUCKET_METHODS = frozenset(get_args(Literal["round", "floor"]))


@dataclass(frozen=True)
class ColumnBucketSpec:
    """Quantize a numeric column to a fixed step between min and max (nulls replaced first)."""

    step: float
    lo: float
    hi: float
    null_as: float
    method: Literal["round", "floor"] = "round"


@dataclass(frozen=True)
class FeatureGeneratorConfig:
    """Evaluator-side config: source columns, display names, hash seed, optional bucketing."""

    source_columns: tuple[str, ...]
    feature_labels: tuple[str, ...]
    hash_seed: int
    column_buckets: tuple[tuple[str, ColumnBucketSpec], ...]

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        return tuple(zip(self.source_columns, self.feature_labels, strict=True))

    def bucket_for(self, source_column: str) -> ColumnBucketSpec | None:
        for name, spec in self.column_buckets:
            if name == source_column:
                return spec
        return None


def load_feature_generator_config(path: Path | str) -> FeatureGeneratorConfig:
    """Parse ``config.yaml`` ``Features``: a mapping ``source: label`` or a list of one-key dicts."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at top level in {p}")
    pairs = _parse_features_list(raw.get("Features") or raw.get("features"), path=p)
    seed = raw.get("hash_seed", raw.get("hashSeed", DEFAULT_HASH_SEED))
    if not isinstance(seed, int):
        raise TypeError(f"hash_seed must be int, got {type(seed).__name__}")
    srcs, labels = zip(*pairs, strict=True)
    buckets = _parse_column_bucketing(
        raw.get("column_bucketing") or raw.get("columnBucketing"),
        feature_sources=set(srcs),
        path=p,
    )
    return FeatureGeneratorConfig(
        source_columns=tuple(srcs),
        feature_labels=tuple(labels),
        hash_seed=seed,
        column_buckets=buckets,
    )


def _parse_features_list(
    features: Any,
    *,
    path: Path,
) -> list[tuple[str, str]]:
    if isinstance(features, dict) and features:
        return [(str(k), str(v)) for k, v in features.items()]
    if not isinstance(features, list) or not features:
        raise ValueError(
            f"{path}: 'Features' must be a non-empty mapping or a list of one-key mappings"
        )
    out: list[tuple[str, str]] = []
    for i, item in enumerate(features):
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(
                f"{path}: Features[{i}] must be a single-key mapping "
                f"like `source_column: Feature label`, got {item!r}"
            )
        (src, label), = item.items()
        out.append((str(src), str(label)))
    return out


def _parse_column_bucketing(
    raw: Any,
    *,
    feature_sources: set[str],
    path: Path,
) -> tuple[tuple[str, ColumnBucketSpec], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise TypeError(f"{path}: column_bucketing must be a mapping, got {type(raw).__name__}")
    out: list[tuple[str, ColumnBucketSpec]] = []
    for col, spec_raw in raw.items():
        col_s = str(col)
        if col_s not in feature_sources:
            raise ValueError(
                f"{path}: column_bucketing key {col_s!r} is not a source column listed under Features"
            )
        if not isinstance(spec_raw, dict):
            raise TypeError(
                f"{path}: column_bucketing[{col_s!r}] must be a mapping, got {type(spec_raw).__name__}"
            )
        step_any = spec_raw.get("step")
        if step_any is None:
            raise ValueError(f"{path}: column_bucketing[{col_s}] missing required 'step'")
        try:
            step_f = float(step_any)
        except (TypeError, ValueError) as e:
            raise TypeError(f"{path}: column_bucketing[{col_s}].step must be numeric") from e
        if not math.isfinite(step_f) or step_f <= 0:
            raise ValueError(f"{path}: column_bucketing[{col_s}].step must be a finite number > 0")
        lo = float(spec_raw.get("min", spec_raw.get("lo", 0.0)))
        hi = float(spec_raw.get("max", spec_raw.get("hi", 1.0)))
        null_as = float(spec_raw.get("null_as", spec_raw.get("null_value", 0.0)))
        method = str(spec_raw.get("method", "round")).lower()
        if method not in _BUCKET_METHODS:
            raise ValueError(
                f"{path}: column_bucketing[{col_s}].method must be one of {sorted(_BUCKET_METHODS)}, got {method!r}"
            )
        if lo >= hi:
            raise ValueError(f"{path}: column_bucketing[{col_s}]: require min < max, got {lo} and {hi}")
        out.append(
            (
                col_s,
                ColumnBucketSpec(
                    step=step_f,
                    lo=lo,
                    hi=hi,
                    null_as=null_as,
                    method=method,  # type: ignore[arg-type]
                ),
            )
        )
    return tuple(sorted(out, key=lambda x: x[0]))
