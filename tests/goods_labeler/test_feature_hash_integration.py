"""Integration checks: canonical stability vs reset_data, merge-back by hash, hash sensitivity."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from feature_generation.baseline_parquet import add_feature_hash_to_locations
from feature_generation.config import FeatureGeneratorConfig, NumericBucketSpec, load_feature_generator_config
from goods_labeler.canonical_features import feature_canonical_maps_from_frame
from goods_labeler.config import feature_and_llm_config, load_labeling_config
from goods_labeler.persist import clear_goods_data_parquets
from goods_labeler.prepared import prepare_labeling_request
from tests.paths import REPO_ROOT

_FISH_YAML = REPO_ROOT / "GoodsEvaluator" / "fish" / "config.yaml"


def _resolved_baseline() -> tuple[Path | None, str]:
    if not _FISH_YAML.is_file():
        return None, "fish config.yaml not in repo checkout"
    paths = load_labeling_config(_FISH_YAML)
    if not paths.baseline_parquet.is_file():
        return None, f"baseline not found at {paths.baseline_parquet}"
    return paths.baseline_parquet, ""


def _fcfg_with_harbor_step(fcfg: FeatureGeneratorConfig, step: float) -> FeatureGeneratorConfig:
    """Same feature config but a different ``natural_harbor_suitability`` bucket step."""
    new_feats: list[Any] = []
    for s in fcfg.features:
        if s.column == "natural_harbor_suitability" and s.used and s.kind == "numeric":
            nb = s.numeric
            assert isinstance(nb, NumericBucketSpec)
            new_nb = NumericBucketSpec(
                step=step,
                lo=nb.lo,
                hi=nb.hi,
                null_as=nb.null_as,
                method=nb.method,
            )
            new_feats.append(replace(s, numeric=new_nb))
        else:
            new_feats.append(s)
    return replace(fcfg, features=tuple(new_feats))


def _synthetic_locations(fcfg: FeatureGeneratorConfig) -> pl.DataFrame:
    """Three rows: two locations share identical features (same hash), one differs."""
    used = list(fcfg.source_columns)
    by_name = {s.column: s for s in fcfg.used_specs}
    row_same_a: list[Any] = []
    for c in used:
        s = by_name[c]
        if s.kind == "boolean":
            row_same_a.append(False)
        elif s.kind == "numeric":
            row_same_a.append(0.37 if c == "natural_harbor_suitability" else 0.0)
        else:
            row_same_a.append(next(iter(s.categorical.values.keys())))  # type: ignore[union-attr]
    row_same_b = list(row_same_a)
    row_diff = list(row_same_a)
    fs = by_name[used[0]]
    if fs.kind == "boolean":
        row_diff[0] = True
    elif fs.kind == "categorical" and fs.categorical is not None:
        ks = list(fs.categorical.values.keys())
        row_diff[0] = ks[-1]
    elif fs.kind == "numeric":
        row_diff[0] = 1.0
    hi = next((i for i, c in enumerate(used) if c == "natural_harbor_suitability"), None)
    if hi is not None:
        row_diff[hi] = 0.99
    data = {c: [row_same_a[i], row_same_b[i], row_diff[i]] for i, c in enumerate(used)}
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
        load_labeling_config(_FISH_YAML),
        goods_data_dir=tmp_path / "goods",
    )
    paths.goods_data_dir.mkdir(parents=True, exist_ok=True)
    fcfg, llm_cfg = feature_and_llm_config(_FISH_YAML)

    prepared_a = prepare_labeling_request(
        _FISH_YAML, fcfg, llm_cfg, paths, rng=random.Random(1)
    )
    pl.DataFrame({"x": [1]}).write_parquet(paths.runs_parquet)
    pl.DataFrame({"y": [1]}).write_parquet(paths.goods_data_dir / "fish_labels.parquet")
    n_del = clear_goods_data_parquets(paths.goods_data_dir)
    assert n_del >= 1

    prepared_b = prepare_labeling_request(
        _FISH_YAML, fcfg, llm_cfg, paths, rng=random.Random(99)
    )
    assert prepared_a.feature_canonical_maps.canonical_tags == prepared_b.feature_canonical_maps.canonical_tags
    assert prepared_a.feature_canonical_maps.hash_to_canonical_tag == prepared_b.feature_canonical_maps.hash_to_canonical_tag


def test_merge_labels_to_all_locations_by_feature_hash():
    """Join label-style rows (one rank per feature_hash) onto every baseline row."""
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
        pytest.skip("natural_harbor_suitability not in used location_features for this config")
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
