"""Tests for calibration YAML defaults and effective N grid (clamped to LLM min/max)."""

from __future__ import annotations

import pytest

from goods_labeler.config import (
    DEFAULT_CALIBRATION_BUDGET_SECONDS,
    DEFAULT_CALIBRATION_GRID,
    DEFAULT_CALIBRATION_POOL_SIZE,
    load_calibration_scheduler_config,
)


def test_load_without_calibration_config_uses_defaults(tmp_path: Path) -> None:
    p = tmp_path / "config.yaml"
    p.write_text("trade_good: test_good\n", encoding="utf-8")
    s = load_calibration_scheduler_config(p)
    assert s.budget_seconds == DEFAULT_CALIBRATION_BUDGET_SECONDS
    assert s.pool_size is None
    assert s.grid is None
    assert s.alpha == pytest.approx(2.0)


def test_load_with_grid_and_pool(tmp_path: Path) -> None:
    p = tmp_path / "config.yaml"
    p.write_text(
        "trade_good: x\ncalibration_config:\n  pool_size: 8\n  grid: [2, 5, 9]\n",
        encoding="utf-8",
    )
    s = load_calibration_scheduler_config(p)
    assert s.pool_size == 8
    assert s.grid == (2, 5, 9)


def test_default_grid_tuple() -> None:
    assert DEFAULT_CALIBRATION_GRID == (2, 4, 7, 10, 13, 17, 23, 30)
    assert DEFAULT_CALIBRATION_POOL_SIZE == 30
    assert DEFAULT_CALIBRATION_BUDGET_SECONDS == 1200.0


def test_effective_grid_clamped_to_n_max() -> None:
    """Same clamp as :func:`goods_labeler.calibration.run_calibration` uses for ``grid_eff``."""
    n_min, n_max = 2, 10
    g = DEFAULT_CALIBRATION_GRID
    grid_eff = tuple(sorted({max(n_min, min(n_max, x)) for x in g}))
    assert grid_eff == (2, 4, 7, 10)
