from __future__ import annotations

import polars as pl

from goods_labeler.preview import feature_pool_stats


def test_feature_pool_stats_counts_dealbreaker_exclusions(tmp_path) -> None:
    baseline = tmp_path / "baseline.parquet"
    pl.DataFrame(
        {
            "location_tag": ["loc_a", "loc_b", "loc_c"],
            "raw_material": ["coffee", "coffee", "coffee"],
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
                "name,enabled,productivity,comment,location_tag,raw_material,"
                "maximum_winter_magnitude",
                "winter,true,,winter impossible,,,severe",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stats = feature_pool_stats(cfg)

    assert stats.baseline_locations == 3
    assert stats.locations_remaining == 1
    assert stats.locations_excluded == 2
    assert stats.combinations_total == 2
    assert stats.combinations_remaining == 1
    assert stats.combinations_excluded == 1
    assert stats.dealbreaker_rules == 1
    assert "1/2 remaining" in stats.summary()
