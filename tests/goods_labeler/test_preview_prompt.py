"""Smoke test for prompt preview (no LLM, no parquet writes)."""

from __future__ import annotations

import pytest

from goods_labeler import load_labeling_config, preview_prompt
from goods_labeler.config import feature_and_llm_config
from tests.paths import REPO_ROOT

_FISH_YAML = REPO_ROOT / "GoodsEvaluator" / "fish" / "config.yaml"


def test_preview_prompt_fish_nonempty():
    if not _FISH_YAML.is_file():
        pytest.skip("fish config not in checkout")
    paths_yaml = _FISH_YAML.resolve()
    if not paths_yaml.parent.joinpath("prompt.py").is_file():
        pytest.skip("fish prompt.py missing")

    baseline = load_labeling_config(paths_yaml).baseline_parquet
    if not baseline.is_file():
        pytest.skip(f"baseline parquet missing: {baseline}")

    r = preview_prompt(paths_yaml, seed=42, ignore_stale_calibration=True)
    _, llm_cfg = feature_and_llm_config(paths_yaml)
    assert r.system.strip()
    assert r.user.strip()
    assert "Task:" in r.user
    assert "fish" in r.user.lower()
    assert llm_cfg.candidates_per_prompt_min <= r.n <= llm_cfg.candidates_per_prompt_max
    assert len(r.shuffled_tags) == r.n
    assert len(r.prompt_sha256) == 64
