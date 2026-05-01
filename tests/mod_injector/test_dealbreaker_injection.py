from __future__ import annotations

import polars as pl
import pytest

from feature_generation import DEALBREAKER_COLUMN
from mod_injector.broadcast import scores_for_good
from mod_injector.validation import check_export_raw_material_coverage, check_raw_material_coverage


def _write_evaluator(tmp_path):
    baseline = tmp_path / "baseline.parquet"
    df = pl.DataFrame(
        {
            "location_tag": ["loc_good", "loc_blocked", "loc_vanilla_coffee", "loc_wheat"],
            # loc_wheat shares used features with loc_good and must keep the same
            # broadcast score even though it is not vanilla coffee.
            "raw_material": ["coffee", "tea", "coffee", "wheat"],
            "super_region": ["andes", "andes", "andes", "andes"],
            "maximum_winter_magnitude": ["none", "severe", "severe", "none"],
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
                "name,enabled,comment,location_tag,raw_material,super_region,"
                "maximum_winter_magnitude",
                "winter,true,winter impossible,,,,severe",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return df, cfg


def test_scores_for_good_forces_dealbreaker_productivity(tmp_path) -> None:
    baseline, cfg = _write_evaluator(tmp_path)

    out = scores_for_good(cfg, scale="rank_uniform").sort("location_tag")

    rows = {r["location_tag"]: r for r in out.iter_rows(named=True)}
    assert rows["loc_blocked"]["productivity"] == pytest.approx(-0.75)
    assert rows["loc_blocked"][DEALBREAKER_COLUMN] is True
    assert rows["loc_good"][DEALBREAKER_COLUMN] is False
    assert rows["loc_good"]["productivity"] == pytest.approx(0.0)
    assert rows["loc_vanilla_coffee"][DEALBREAKER_COLUMN] is False
    vprod = rows["loc_vanilla_coffee"]["productivity"]
    assert vprod is None or abs(float(vprod) - (-0.75)) > 1e-6
    assert rows["loc_wheat"]["mmr"] is not None
    assert rows["loc_wheat"]["productivity"] is not None
    assert rows["loc_good"]["mmr"] is not None
    assert rows["loc_good"]["productivity"] is not None
    report = check_raw_material_coverage(
        out,
        baseline,
        "coffee",
        dealbreaker_col=DEALBREAKER_COLUMN,
        strict=True,
    )
    assert report.ok
    export_report = check_export_raw_material_coverage(
        out,
        baseline,
        "coffee",
        dealbreaker_col=DEALBREAKER_COLUMN,
        strict=True,
    )
    assert export_report.ok
    assert (
        export_report.forced_dealbreaker_rows
        + export_report.labeler_broadcast_rows
        == export_report.rows_with_raw_material
    )


def test_scores_for_good_can_override_dealbreaker_productivity(tmp_path) -> None:
    _, cfg = _write_evaluator(tmp_path)

    out = scores_for_good(
        cfg,
        scale="rank_uniform",
        null_productivity=-0.6,
    ).sort("location_tag")

    rows = {r["location_tag"]: r for r in out.iter_rows(named=True)}
    assert rows["loc_blocked"]["productivity"] == pytest.approx(-0.6)
    assert rows["loc_blocked"][DEALBREAKER_COLUMN] is True
