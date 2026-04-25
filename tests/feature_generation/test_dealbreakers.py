from __future__ import annotations

import polars as pl

from feature_generation import (
    DEALBREAKER_COLUMN,
    add_feature_hash_to_locations,
    build_unique_feature_frame,
    load_feature_generator_config,
)


def _write_dealbreaker_fixture(tmp_path) -> tuple[pl.DataFrame, object]:
    baseline = tmp_path / "baseline.parquet"
    df = pl.DataFrame(
        {
            "location_tag": ["loc_good", "loc_blocked"],
            "raw_material": ["coffee", "coffee"],
            "super_region": ["andes", "andes"],
            "maximum_winter_magnitude": ["none", "severe"],
        }
    )
    df.write_parquet(baseline)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
trade_good: coffee
baseline_parquet: baseline.parquet
dealbreaker_productivity: -0.75
location_features:
  location_tag:
    used: false
    kind: identifier
  raw_material:
    used: false
    kind: categorical
  super_region:
    used: false
    kind: categorical
  maximum_winter_magnitude:
    used: true
    kind: categorical
    label: Winter
    dealbreaker_values:
    - severe
    values:
      none: none
      severe: severe
""".lstrip(),
        encoding="utf-8",
    )
    return df, cfg


def test_dealbreakers_are_excluded_from_labeler_feature_pool(tmp_path) -> None:
    df, cfg = _write_dealbreaker_fixture(tmp_path)

    all_locations = add_feature_hash_to_locations(df, cfg)
    assert all_locations["location_tag"].to_list() == ["loc_good", "loc_blocked"]

    out = add_feature_hash_to_locations(df, cfg, exclude_dealbreakers=True)
    assert out["location_tag"].to_list() == ["loc_good"]

    features = build_unique_feature_frame(tmp_path / "baseline.parquet", cfg)
    assert features["Winter"].to_list() == ["none"]


def test_dealbreakers_can_be_marked_without_excluding_for_injection(tmp_path) -> None:
    df, cfg = _write_dealbreaker_fixture(tmp_path)
    fgc = load_feature_generator_config(cfg)

    out = add_feature_hash_to_locations(
        df,
        fgc,
        exclude_dealbreakers=False,
        include_dealbreaker_column=True,
    ).sort("location_tag")

    assert fgc.dealbreaker_productivity == -0.75
    assert out.select("location_tag", DEALBREAKER_COLUMN).to_dicts() == [
        {"location_tag": "loc_blocked", DEALBREAKER_COLUMN: True},
        {"location_tag": "loc_good", DEALBREAKER_COLUMN: False},
    ]
