"""Integration checks: canonical stability vs reset_data, merge-back by hash, hash sensitivity."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from feature_generation.baseline_parquet import add_feature_hash_to_locations
from feature_generation.config import ColumnBucketSpec, FeatureGeneratorConfig, load_feature_generator_config
from labeling_fish.canonical_features import feature_canonical_maps_from_frame
from labeling_fish.config import feature_and_llm_config, load_fish_labeling_config
from labeling_fish.persist import clear_goods_data_parquets
from labeling_fish.prepared import prepare_fish_labeling_request
from tests.paths import REPO_ROOT

_FISH_YAML = REPO_ROOT / "GoodsEvaluator" / "fish" / "config.yaml"


def _resolved_baseline() -> tuple[Path | None, str]:
    if not _FISH_YAML.is_file():
        return None, "fish config.yaml not in repo checkout"
    paths = load_fish_labeling_config(_FISH_YAML)
    if not paths.baseline_parquet.is_file():
        return None, f"baseline not found at {paths.baseline_parquet}"
    return paths.baseline_parquet, ""


def _fcfg_with_harbor_step(fcfg: FeatureGeneratorConfig, step: float) -> FeatureGeneratorConfig:
    """Same feature config but a different ``natural_harbor_suitability`` bucket step."""
    new_b: list[tuple[str, ColumnBucketSpec]] = []
    found = False
    for name, spec in fcfg.column_buckets:
        if name == "natural_harbor_suitability":
            new_b.append(
                (
                    name,
                    ColumnBucketSpec(
                        step=step,
                        lo=spec.lo,
                        hi=spec.hi,
                        null_as=spec.null_as,
                        method=spec.method,
                    ),
                )
            )
            found = True
        else:
            new_b.append((name, spec))
    if not found:
        new_b.append(
            (
                "natural_harbor_suitability",
                ColumnBucketSpec(step=step, lo=0.0, hi=1.0, null_as=0.0, method="round"),
            )
        )
    return replace(fcfg, column_buckets=tuple(sorted(new_b, key=lambda x: x[0])))


def _synthetic_locations(fcfg: FeatureGeneratorConfig) -> pl.DataFrame:
    """Three rows: two locations share identical features (same hash), one differs."""
    n = len(fcfg.source_columns)
    row_same_a = [0] * n
    row_same_b = [0] * n
    row_diff = [1 if c == fcfg.source_columns[0] else 0 for c in fcfg.source_columns]
    for i, c in enumerate(fcfg.source_columns):
        if c == "natural_harbor_suitability":
            row_same_a[i] = 0.37
            row_same_b[i] = 0.37
    hi = next(
        (i for i, c in enumerate(fcfg.source_columns) if c == "natural_harbor_suitability"),
        None,
    )
    if hi is not None:
        row_diff = list(row_diff)
        row_diff[hi] = 0.99
    data = {c: [row_same_a[i], row_same_b[i], row_diff[i]] for i, c in enumerate(fcfg.source_columns)}
    data["location_tag"] = ["loc_zz_shared_a", "loc_aa_shared_b", "loc_mm_unique"]
    return pl.DataFrame(data)


@pytest.mark.integration
def test_prepare_canonical_maps_identical_before_and_after_goods_data_reset(tmp_path):
    """
    ``reset_data`` / clearing goods parquets must not change canonical tag-per-hash maps;
    those come only from the baseline + feature YAML.
    """
    baseline, skip_reason = _resolved_baseline()
    if baseline is None:
        pytest.skip(skip_reason)

    paths = replace(
        load_fish_labeling_config(_FISH_YAML),
        goods_data_dir=tmp_path / "goods",
    )
    paths.goods_data_dir.mkdir(parents=True, exist_ok=True)
    fcfg, llm_cfg = feature_and_llm_config(_FISH_YAML)

    prepared_a = prepare_fish_labeling_request(
        _FISH_YAML, fcfg, llm_cfg, paths, rng=random.Random(1)
    )
    pl.DataFrame({"x": [1]}).write_parquet(paths.goods_data_dir / "fish_ranking_runs.parquet")
    pl.DataFrame({"y": [1]}).write_parquet(paths.goods_data_dir / "fish_labels.parquet")
    n_del = clear_goods_data_parquets(paths.goods_data_dir)
    assert n_del >= 1

    prepared_b = prepare_fish_labeling_request(
        _FISH_YAML, fcfg, llm_cfg, paths, rng=random.Random(99)
    )
    assert prepared_a.feature_canonical_maps.canonical_tags == prepared_b.feature_canonical_maps.canonical_tags
    assert prepared_a.feature_canonical_maps.hash_to_canonical_tag == prepared_b.feature_canonical_maps.hash_to_canonical_tag


def test_merge_labels_to_all_locations_by_feature_hash():
    """Join fish-style labels (one rank per feature_hash) onto every baseline row."""
    assert _FISH_YAML.is_file()
    fcfg = load_feature_generator_config(_FISH_YAML)
    df0 = _synthetic_locations(fcfg)
    df = add_feature_hash_to_locations(df0, fcfg, hash_column="feature_hash")
    maps = feature_canonical_maps_from_frame(df)

    canon = pl.DataFrame(
        {
            "feature_hash": list(maps.hash_to_canonical_tag.keys()),
            "label_rank": list(range(1, len(maps.hash_to_canonical_tag) + 1)),
        }
    )
    merged = df.join(canon, on="feature_hash", how="left")
    assert merged["label_rank"].null_count() == 0
    h_shared = int(df.filter(pl.col("location_tag") == "loc_aa_shared_b")["feature_hash"][0])
    sub = merged.filter(pl.col("feature_hash") == h_shared)
    assert sub["label_rank"].n_unique() == 1
    assert sub.height == 2


def test_feature_hash_depends_on_seed_and_on_bucketed_values():
    """Hashes must change when YAML hash_seed changes, raw features change, or bucketing changes."""
    assert _FISH_YAML.is_file()
    fcfg = load_feature_generator_config(_FISH_YAML)
    if "natural_harbor_suitability" not in fcfg.source_columns:
        pytest.skip("natural_harbor_suitability not in Features for this config")
    df0 = _synthetic_locations(fcfg)
    df_a = add_feature_hash_to_locations(df0, fcfg, hash_column="feature_hash")

    fcfg_other_seed = replace(fcfg, hash_seed=fcfg.hash_seed + 1)
    df_seed = add_feature_hash_to_locations(df0, fcfg_other_seed, hash_column="feature_hash")
    assert not df_a["feature_hash"].equals(df_seed["feature_hash"])

    new_vals = df0["natural_harbor_suitability"].to_list()
    new_vals[0] = 0.99
    df_tweaked = df0.with_columns(pl.Series("natural_harbor_suitability", new_vals))
    df_b = add_feature_hash_to_locations(df_tweaked, fcfg, hash_column="feature_hash")
    assert df_a["feature_hash"][0] != df_b["feature_hash"][0]

    fcfg_wide = _fcfg_with_harbor_step(fcfg, 0.5)
    df_wide = add_feature_hash_to_locations(df0, fcfg_wide, hash_column="feature_hash")
    assert df_a["feature_hash"][0] != df_wide["feature_hash"][0]
