"""Tests for ``python -m goods_labeler create-good``."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import yaml

from goods_labeler.config import load_labeling_config
from goods_labeler.create_good import run_create_good
from tests.paths import REPO_ROOT

_WHEAT = REPO_ROOT / "GoodsEvaluator" / "wheat"


@pytest.mark.skipif(not _WHEAT.is_dir(), reason="GoodsEvaluator/wheat not in checkout")
def test_create_good_scaffold_and_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    (repo / "GoodsEvaluator").mkdir(parents=True)
    shutil.copytree(_WHEAT, repo / "GoodsEvaluator" / "wheat", dirs_exist_ok=True)
    (repo / "pyproject.toml").write_text("# test\n", encoding="utf-8")

    monkeypatch.chdir(repo)
    name = "zephyr_eval_test"
    assert run_create_good(["--from", "wheat", name]) == 0

    dst_cfg = repo / "GoodsEvaluator" / name / "config.yaml"
    assert dst_cfg.is_file()
    dumped = yaml.safe_load(dst_cfg.read_text(encoding="utf-8"))
    assert isinstance(dumped, dict)
    assert dumped.get("trade_good") == name
    for k in ("goods_data_dir", "runs_filename", "results_filename"):
        assert k not in dumped

    paths = load_labeling_config(dst_cfg)
    assert paths.trade_good == name
    assert paths.runs_filename == f"{name}_ranking_runs.parquet"
    assert paths.results_filename == f"{name}_labels.parquet"

    features_nb = repo / "GoodsEvaluator" / name / "features.ipynb"
    nb_txt = features_nb.read_text(encoding="utf-8")
    assert f'\\"GOODS_EVALUATOR_GOOD\\", \\"{name}\\")' in nb_txt
    assert '\\"GOODS_EVALUATOR_GOOD\\", \\"wheat\\")' not in nb_txt
