"""Tests for :func:`goods_labeler.evaluator_discovery.resolve_evaluator_config_yaml`."""

from __future__ import annotations

from pathlib import Path

import pytest

from goods_labeler.evaluator_discovery import resolve_evaluator_config_yaml


def test_resolve_from_cwd_good_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = tmp_path / "GoodsEvaluator" / "millet"
    good.mkdir(parents=True)
    (good / "config.yaml").write_text("trade_good: millet\n", encoding="utf-8")
    (good / "prompt.py").write_text("# stub\n", encoding="utf-8")
    monkeypatch.chdir(good)
    assert resolve_evaluator_config_yaml().name == "config.yaml"
    assert resolve_evaluator_config_yaml().parent.name == "millet"


def test_resolve_from_repo_root_prefers_env_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text("# x\n", encoding="utf-8")
    gev = tmp_path / "GoodsEvaluator"
    for name in ("alpha", "beta"):
        d = gev / name
        d.mkdir(parents=True)
        (d / "config.yaml").write_text(f"trade_good: {name}\n", encoding="utf-8")
        (d / "prompt.py").write_text("#\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOODS_EVALUATOR_GOOD", "beta")
    try:
        p = resolve_evaluator_config_yaml()
        assert p.parent.name == "beta"
    finally:
        monkeypatch.delenv("GOODS_EVALUATOR_GOOD", raising=False)


def test_resolve_goods_labeler_config_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "x" / "config.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("trade_good: x\n", encoding="utf-8")
    monkeypatch.setenv("GOODS_LABELER_CONFIG", str(cfg))
    try:
        assert resolve_evaluator_config_yaml() == cfg.resolve()
    finally:
        monkeypatch.delenv("GOODS_LABELER_CONFIG", raising=False)
