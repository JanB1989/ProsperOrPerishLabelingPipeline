"""Defaults in :func:`goods_labeler.config.load_labeling_config` from ``trade_good``."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from goods_labeler.config import load_labeling_config, load_testing_stability_config


def test_load_labeling_config_derives_paths_from_trade_good(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        textwrap.dedent(
            """
            trade_good: rice
            """
        ).strip(),
        encoding="utf-8",
    )
    paths = load_labeling_config(cfg)
    assert paths.trade_good == "rice"
    assert paths.runs_filename == "rice_ranking_runs.parquet"
    assert paths.results_filename == "rice_labels.parquet"
    expected_goods = (cfg.parent / "../../goods_data/rice").resolve()
    assert paths.goods_data_dir == expected_goods


def test_load_labeling_config_explicit_overrides(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "trade_good": "fish",
                "goods_data_dir": "./mydata",
                "runs_filename": "custom_runs.parquet",
                "results_filename": "custom_labels.parquet",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    paths = load_labeling_config(cfg)
    assert paths.goods_data_dir == (tmp_path / "mydata").resolve()
    assert paths.runs_filename == "custom_runs.parquet"
    assert paths.results_filename == "custom_labels.parquet"


def test_load_testing_stability_default_result_filename(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        textwrap.dedent(
            """
            trade_good: barley
            testing_config:
              identical_prompt_repeats: 3
              fixed_prompt_seed: 1
            """
        ).strip(),
        encoding="utf-8",
    )
    st = load_testing_stability_config(cfg)
    assert st is not None
    assert st.result_filename == "barley_stability_runs.parquet"


def test_load_testing_stability_explicit_result_filename(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        textwrap.dedent(
            """
            trade_good: barley
            testing_config:
              identical_prompt_repeats: 2
              result_filename: custom_stability.parquet
            """
        ).strip(),
        encoding="utf-8",
    )
    st = load_testing_stability_config(cfg)
    assert st is not None
    assert st.result_filename == "custom_stability.parquet"
