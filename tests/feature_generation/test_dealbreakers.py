from __future__ import annotations

import polars as pl

from feature_generation import (
    DEALBREAKER_COLUMN,
    DEALBREAKER_PRODUCTIVITY_COLUMN,
    add_feature_hash_to_locations,
    build_unique_feature_frame,
    load_feature_generator_config,
)


def _write_dealbreaker_fixture(tmp_path) -> tuple[pl.DataFrame, object]:
    baseline = tmp_path / "baseline.parquet"
    df = pl.DataFrame(
        {
            "location_tag": ["loc_good", "loc_blocked"],
            # Blocked row must not be vanilla ``coffee`` or default raw-good protection clears the dealbreaker.
            "raw_material": ["coffee", "tea"],
            "super_region": ["andes", "andes"],
            "maximum_winter_magnitude": ["none", "severe"],
            "has_river": [True, False],
        }
    )
    df.write_parquet(baseline)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
trade_good: coffee
baseline_parquet: baseline.parquet
dealbreaker_productivity: -0.75
dealbreaker_rules_csv: dealbreakers.csv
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
    values:
      none: none
      severe: {label: severe}
  has_river:
    used: true
    kind: boolean
    label: River
    true_as: {label: 'yes'}
    false_as: {label: 'no'}
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "dealbreakers.csv").write_text(
        "\n".join(
            [
                "name,enabled,comment,location_tag,raw_material,super_region,"
                "maximum_winter_magnitude,has_river",
                "winter,true,winter impossible,,,,severe,",
                "no_river,true,river required,,,,,false",
            ]
        )
        + "\n",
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
    assert features.select("Winter", "River").to_dicts() == [{"Winter": "none", "River": "yes"}]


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
    assert [r.name for r in fgc.dealbreaker_rules] == ["winter", "no_river"]
    by_column = {s.column: s for s in fgc.used_specs}
    assert by_column["has_river"].boolean is not None
    assert by_column["has_river"].boolean.true_as == "yes"
    assert by_column["has_river"].boolean.false_as == "no"
    assert by_column["has_river"].dealbreaker_values == ()
    assert out.select(
        "location_tag",
        DEALBREAKER_COLUMN,
        DEALBREAKER_PRODUCTIVITY_COLUMN,
    ).to_dicts() == [
        {
            "location_tag": "loc_blocked",
            DEALBREAKER_COLUMN: True,
            DEALBREAKER_PRODUCTIVITY_COLUMN: None,
        },
        {
            "location_tag": "loc_good",
            DEALBREAKER_COLUMN: False,
            DEALBREAKER_PRODUCTIVITY_COLUMN: None,
        },
    ]


def test_existing_raw_good_keeps_matching_locations_in_labeler_pool(tmp_path) -> None:
    """Locations that already have this good as ``raw_material`` are never dealbroken away."""
    baseline = tmp_path / "baseline.parquet"
    pl.DataFrame(
        {
            "location_tag": ["loc_mild", "loc_severe_vanilla"],
            "raw_material": ["coffee", "coffee"],
            "maximum_winter_magnitude": ["none", "severe"],
            "has_river": [True, True],
        }
    ).write_parquet(baseline)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
trade_good: coffee
baseline_parquet: baseline.parquet
dealbreaker_rules_csv: dealbreakers.csv
location_features:
  location_tag:
    used: false
    kind: identifier
  raw_material:
    used: false
    kind: categorical
  maximum_winter_magnitude:
    used: true
    kind: categorical
    label: Winter
    values:
      none: none
      severe: {label: severe}
  has_river:
    used: true
    kind: boolean
    label: River
    true_as: {label: 'yes'}
    false_as: {label: 'no'}
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "dealbreakers.csv").write_text(
        "\n".join(
            [
                "name,enabled,comment,location_tag,raw_material,"
                "maximum_winter_magnitude,has_river",
                "winter,true,too cold,,,severe,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = pl.read_parquet(baseline)
    out = add_feature_hash_to_locations(df, cfg, exclude_dealbreakers=True).sort("location_tag")
    assert out["location_tag"].to_list() == ["loc_mild", "loc_severe_vanilla"]


def test_protect_existing_raw_good_false_still_excludes_vanilla_raw_good(tmp_path) -> None:
    baseline = tmp_path / "baseline.parquet"
    pl.DataFrame(
        {
            "location_tag": ["loc_good", "loc_blocked"],
            "raw_material": ["coffee", "coffee"],
            "maximum_winter_magnitude": ["none", "severe"],
            "has_river": [True, True],
        }
    ).write_parquet(baseline)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
trade_good: coffee
protect_existing_raw_good: false
baseline_parquet: baseline.parquet
dealbreaker_rules_csv: dealbreakers.csv
location_features:
  location_tag:
    used: false
    kind: identifier
  raw_material:
    used: false
    kind: categorical
  maximum_winter_magnitude:
    used: true
    kind: categorical
    label: Winter
    values:
      none: none
      severe: {label: severe}
  has_river:
    used: true
    kind: boolean
    label: River
    true_as: {label: 'yes'}
    false_as: {label: 'no'}
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "dealbreakers.csv").write_text(
        "\n".join(
            [
                "name,enabled,comment,location_tag,raw_material,"
                "maximum_winter_magnitude,has_river",
                "winter,true,too cold,,,severe,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = pl.read_parquet(baseline)
    out = add_feature_hash_to_locations(df, cfg, exclude_dealbreakers=True)
    assert out["location_tag"].to_list() == ["loc_good"]
