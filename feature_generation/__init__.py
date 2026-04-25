"""Turn baseline location parquet + evaluator YAML into unique feature rows with hashes."""

from .baseline_parquet import (
    DEALBREAKER_COLUMN,
    add_feature_hash_to_locations,
    build_unique_feature_frame,
)
from .config import (
    DEFAULT_HASH_SEED,
    BooleanSpec,
    CategoricalSpec,
    ColumnBucketSpec,
    FeatureGeneratorConfig,
    LocationFeatureSpec,
    NumericBinSpec,
    NumericBucketSpec,
    NumericPassthroughSpec,
    load_feature_generator_config,
)

__all__ = [
    "DEFAULT_HASH_SEED",
    "DEALBREAKER_COLUMN",
    "BooleanSpec",
    "CategoricalSpec",
    "ColumnBucketSpec",
    "FeatureGeneratorConfig",
    "LocationFeatureSpec",
    "NumericBinSpec",
    "NumericBucketSpec",
    "NumericPassthroughSpec",
    "add_feature_hash_to_locations",
    "build_unique_feature_frame",
    "load_feature_generator_config",
]
