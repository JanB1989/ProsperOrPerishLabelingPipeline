from __future__ import annotations

import polars as pl

from goods_labeler.preview import feature_pool_stats


def test_feature_pool_stats_counts_dealbreaker_exclusions(tmp_path) -> None:
    baseline = tmp_path / "baseline.parquet"
    pl.DataFrame(
        {
            "location_tag": ["loc_a", "loc_b", "loc_c"],
            # loc_b is dealbroken; loc_c matches the winter rule but is vanilla coffee so protected.
            "raw_material": ["coffee", "tea", "coffee"],
            "maximum_winter_magnitude": ["none", "severe", "severe"],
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
      none: {label: none}
      severe: {label: severe}
labeling_model_config:
  model_name: test
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "dealbreakers.csv").write_text(
        "\n".join(
            [
                "name,enabled,comment,location_tag,raw_material,"
                "maximum_winter_magnitude",
                "winter,true,winter impossible,,,severe",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stats = feature_pool_stats(cfg)

    assert stats.baseline_locations == 3
    assert stats.locations_remaining == 2
    assert stats.locations_excluded == 1
    assert stats.combinations_total == 2
    assert stats.combinations_remaining == 2
    assert stats.combinations_excluded == 0
    assert stats.dealbreaker_rules == 1
    assert stats.protect_existing_raw_good is True
    assert stats.raw_good_spare_locations == 1
    assert stats.raw_good_spare_combinations == 1
    assert stats.raw_good_spare_combinations_exclusive == 1
    s = stats.summary()
    assert "2/2 remaining" in s and "2/3 remaining" in s
    assert "raw_good protection" in s
    assert "spared 1 location(s)" in s
    assert "1 of those hashes" in s
