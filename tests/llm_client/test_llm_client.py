"""Tests for :mod:`llm_client` (mirrors top-level :mod:`llm_client` package)."""

from __future__ import annotations

import pytest

from llm_client import LlmHttpError, complete_chat, load_labeling_model_config
from tests.paths import REPO_ROOT

_FISH_CONFIG = REPO_ROOT / "GoodsEvaluator" / "fish" / "config.yaml"


def test_load_labeling_config_from_fish_yaml():
    cfg = load_labeling_model_config(_FISH_CONFIG)
    assert cfg.model_url.startswith("http")
    assert cfg.model_name
    assert cfg.api_key


@pytest.mark.integration
def test_basic_prompt_against_configured_endpoint():
    """Requires LM Studio (or compatible) serving the model at ``model_url``."""
    cfg = load_labeling_model_config(_FISH_CONFIG)
    try:
        reply = complete_chat(
            cfg,
            [{"role": "user", "content": "Reply with a single word: pong"}],
            max_tokens=32,
        )
    except LlmHttpError as e:
        pytest.fail(f"LLM call failed: {e} (status={e.status}, body={e.body!r})")
    assert reply.strip(), "empty assistant content"
