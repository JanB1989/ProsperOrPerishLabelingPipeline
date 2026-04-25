"""Turn baseline location parquet + evaluator YAML into unique feature rows with hashes."""

from .baseline_parquet import (
    DEALBREAKER_COLUMN,
    DEALBREAKER_PRODUCTIVITY_COLUMN,
    add_feature_hash_to_locations,
    build_unique_feature_frame,
)
from .config import (
    DEFAULT_HASH_SEED,
    BooleanSpec,
    CategoricalSpec,
    ColumnBucketSpec,
    DealbreakerRule,
    FeatureGeneratorConfig,
    LocationFeatureSpec,
    NumericBinSpec,
    NumericBucketSpec,
    NumericPassthroughSpec,
    load_feature_generator_config,
)
from .dealbreaker_csv import DealbreakerCsvSyncResult, sync_dealbreaker_csv

__all__ = [
    "DEFAULT_HASH_SEED",
    "DEALBREAKER_COLUMN",
    "DEALBREAKER_PRODUCTIVITY_COLUMN",
    "BooleanSpec",
    "CategoricalSpec",
    "ColumnBucketSpec",
    "DealbreakerRule",
    "FeatureGeneratorConfig",
    "LocationFeatureSpec",
    "NumericBinSpec",
    "NumericBucketSpec",
    "NumericPassthroughSpec",
    "add_feature_hash_to_locations",
    "build_unique_feature_frame",
    "load_feature_generator_config",
    "DealbreakerCsvSyncResult",
    "sync_dealbreaker_csv",
]
