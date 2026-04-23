"""Inspect the exact system+user prompt for a config without calling the LLM."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from .config import feature_and_llm_config, load_labeling_config
from .prepared import PreparedLabelingRequest, prepare_labeling_request


@dataclass(frozen=True)
class PreviewedPrompt:
    system: str
    user: str
    n: int
    shuffled_tags: list[str]
    picked_tag_feature_hash: dict[str, int]
    prompt_sha256: str


def preview_prompt(
    config_yaml: Path | str,
    *,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> PreviewedPrompt:
    """
    Build one prompt using the same OpenSkill + shuffle path as production (read-only).

    Does not append to Parquet or call the LLM. Uses existing ``runs_parquet`` on disk
    if present so the preview matches what the next live round would look like.
    """
    yp = Path(config_yaml).resolve()
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    if rng is None:
        rng = random.Random(seed) if seed is not None else random.Random()
    prepared = prepare_labeling_request(yp, fcfg, llm_cfg, paths, rng=rng)
    system = ""
    user = ""
    for m in prepared.messages:
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "system":
            system = content
        elif role == "user":
            user = content
    return PreviewedPrompt(
        system=system,
        user=user,
        n=prepared.n,
        shuffled_tags=list(prepared.shuff_tags),
        picked_tag_feature_hash=dict(prepared.picked_tag_feature_hash),
        prompt_sha256=prepared.prompt_sha256,
    )


def prepared_for_preview(
    config_yaml: Path | str,
    *,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> PreparedLabelingRequest:
    """Return the full :class:`PreparedLabelingRequest` (for advanced notebook use)."""
    yp = Path(config_yaml).resolve()
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    if rng is None:
        rng = random.Random(seed) if seed is not None else random.Random()
    return prepare_labeling_request(yp, fcfg, llm_cfg, paths, rng=rng)
