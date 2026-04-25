from __future__ import annotations

import polars as pl

from feature_generation import DEALBREAKER_COLUMN
from mod_injector.broadcast import scores_for_good
from mod_injector.validation import check_raw_material_coverage


def _write_evaluator(tmp_path):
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
goods_data_dir: goods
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
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "dealbreakers.csv").write_text(
        "\n".join(
            [
                "name,enabled,productivity,comment,location_tag,raw_material,super_region,"
                "maximum_winter_magnitude",
                "winter,true,,winter impossible,,,,severe",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return df, cfg


def test_scores_for_good_forces_dealbreaker_productivity(tmp_path) -> None:
    baseline, cfg = _write_evaluator(tmp_path)

    out = scores_for_good(cfg, scale="rank_uniform").sort("location_tag")

    assert out.select("location_tag", "productivity", DEALBREAKER_COLUMN).to_dicts() == [
        {"location_tag": "loc_blocked", "productivity": -0.75, DEALBREAKER_COLUMN: True},
        {"location_tag": "loc_good", "productivity": 0.0, DEALBREAKER_COLUMN: False},
    ]
    report = check_raw_material_coverage(
        out,
        baseline,
        "coffee",
        dealbreaker_col=DEALBREAKER_COLUMN,
        strict=True,
    )
    assert report.ok
