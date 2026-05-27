from __future__ import annotations

from pathlib import Path

import polars as pl

from mod_injector.readiness import check_good_readiness


def _write_evaluator(tmp_path: Path) -> tuple[pl.DataFrame, Path, Path]:
    baseline = pl.DataFrame(
        {
            "location_tag": ["loc_a", "loc_b", "loc_c"],
            "raw_material": ["coffee", "coffee", "coffee"],
            "terrain": ["hills", "plains", "jungle"],
        }
    )
    baseline_path = tmp_path / "baseline.parquet"
    baseline.write_parquet(baseline_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
trade_good: coffee
baseline_parquet: baseline.parquet
goods_data_dir: goods
location_features:
  location_tag:
    used: false
    kind: identifier
  raw_material:
    used: false
    kind: categorical
  terrain:
    used: true
    kind: categorical
    label: Terrain
    values:
      hills: hills
      plains: plains
      jungle: jungle
""".lstrip(),
        encoding="utf-8",
    )
    goods_dir = tmp_path / "goods"
    goods_dir.mkdir()
    return baseline, cfg, goods_dir


def _write_runs(path: Path, rankings: list[list[str]]) -> None:
    pl.DataFrame(
        {
            "round_index": list(range(len(rankings))),
            "parse_ok": [True] * len(rankings),
            "model_ranking_tags": rankings,
        }
    ).write_parquet(path)


def test_good_readiness_skips_missing_runs(tmp_path: Path) -> None:
    baseline, cfg, _goods_dir = _write_evaluator(tmp_path)

    readiness = check_good_readiness(
        trade_good="coffee",
        evaluator_config=cfg,
        baseline=baseline,
    )

    assert not readiness.ready
    assert "missing production runs parquet" in readiness.reason


def test_good_readiness_requires_all_canonical_tags_activated(tmp_path: Path) -> None:
    baseline, cfg, goods_dir = _write_evaluator(tmp_path)
    _write_runs(goods_dir / "coffee_ranking_runs.parquet", [["loc_a", "loc_b"]])
    pl.DataFrame({"location_tag": ["loc_a", "loc_b"]}).write_parquet(
        goods_dir / "coffee_labels.parquet"
    )

    readiness = check_good_readiness(
        trade_good="coffee",
        evaluator_config=cfg,
        baseline=baseline,
    )

    assert not readiness.ready
    assert "activated 2/3" in readiness.reason


def test_good_readiness_allows_configured_unactivated_overlay_targets(tmp_path: Path) -> None:
    baseline, cfg, goods_dir = _write_evaluator(tmp_path)
    _write_runs(goods_dir / "coffee_ranking_runs.parquet", [["loc_a", "loc_b"]])
    pl.DataFrame({"location_tag": ["loc_a", "loc_b"]}).write_parquet(
        goods_dir / "coffee_labels.parquet"
    )

    readiness = check_good_readiness(
        trade_good="coffee",
        evaluator_config=cfg,
        baseline=baseline,
        allowed_unactivated_tags={"loc_c"},
    )

    assert readiness.ready
    assert readiness.activated_tags == 2
    assert readiness.pool_tags == 3


def test_good_readiness_ready_when_all_tags_activated(tmp_path: Path) -> None:
    baseline, cfg, goods_dir = _write_evaluator(tmp_path)
    _write_runs(
        goods_dir / "coffee_ranking_runs.parquet",
        [["loc_a", "loc_b"], ["loc_b", "loc_c"]],
    )
    pl.DataFrame({"location_tag": ["loc_a", "loc_b", "loc_c"]}).write_parquet(
        goods_dir / "coffee_labels.parquet"
    )

    readiness = check_good_readiness(
        trade_good="coffee",
        evaluator_config=cfg,
        baseline=baseline,
    )

    assert readiness.ready
    assert readiness.activated_tags == 3
    assert readiness.pool_tags == 3
