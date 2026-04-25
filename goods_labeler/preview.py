"""Inspect the exact system+user prompt for a config without calling the LLM."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from feature_generation.baseline_parquet import (
    DEALBREAKER_COLUMN,
    add_feature_hash_to_locations,
)
from feature_generation.config import load_feature_generator_config
from feature_generation.dealbreaker_csv import DealbreakerCsvSyncResult, sync_dealbreaker_csv
from .config import feature_and_llm_config, load_labeling_config
from .prepared import PreparedLabelingRequest, prepare_labeling_request
from .run import ensure_production_calibration_loaded


@dataclass(frozen=True)
class PreviewedPrompt:
    system: str
    user: str
    n: int
    shuffled_tags: list[str]
    picked_tag_feature_hash: dict[str, int]
    prompt_sha256: str


@dataclass(frozen=True)
class FeaturePoolStats:
    """Feature-combination counts after applying the current evaluator config."""

    baseline_locations: int
    locations_remaining: int
    locations_excluded: int
    combinations_total: int
    combinations_remaining: int
    combinations_excluded: int
    dealbreaker_rules: int

    @property
    def location_exclusion_pct(self) -> float:
        if self.baseline_locations <= 0:
            return 0.0
        return 100.0 * self.locations_excluded / self.baseline_locations

    @property
    def combination_exclusion_pct(self) -> float:
        if self.combinations_total <= 0:
            return 0.0
        return 100.0 * self.combinations_excluded / self.combinations_total

    def summary(self) -> str:
        return (
            f"feature combinations: {self.combinations_remaining:,}/{self.combinations_total:,} "
            f"remaining ({self.combinations_excluded:,} excluded, "
            f"{self.combination_exclusion_pct:.1f}%). "
            f"locations: {self.locations_remaining:,}/{self.baseline_locations:,} remaining "
            f"({self.locations_excluded:,} excluded, {self.location_exclusion_pct:.1f}%). "
            f"dealbreaker rules: {self.dealbreaker_rules:,}"
        )


def feature_pool_stats(config_yaml: Path | str) -> FeaturePoolStats:
    """Return current feature-pool size before/after dealbreaker exclusions."""
    yp = Path(config_yaml).resolve()
    paths = load_labeling_config(yp)
    fcfg = load_feature_generator_config(yp)
    need_cols = list(
        dict.fromkeys(["location_tag", *fcfg.source_columns, *fcfg.dealbreaker_columns])
    )
    df0 = pl.read_parquet(paths.baseline_parquet, columns=need_cols)
    hashed = add_feature_hash_to_locations(
        df0,
        fcfg,
        hash_column="feature_hash",
        exclude_dealbreakers=False,
        include_dealbreaker_column=True,
    )
    total_locations = int(hashed.height)
    total_combinations = int(hashed["feature_hash"].n_unique()) if total_locations else 0
    remaining = hashed.filter(~pl.col(DEALBREAKER_COLUMN))
    remaining_locations = int(remaining.height)
    remaining_combinations = int(remaining["feature_hash"].n_unique()) if remaining_locations else 0
    return FeaturePoolStats(
        baseline_locations=total_locations,
        locations_remaining=remaining_locations,
        locations_excluded=total_locations - remaining_locations,
        combinations_total=total_combinations,
        combinations_remaining=remaining_combinations,
        combinations_excluded=total_combinations - remaining_combinations,
        dealbreaker_rules=len(fcfg.dealbreaker_rules),
    )


def sync_dealbreakers_for_preview(config_yaml: Path | str) -> DealbreakerCsvSyncResult:
    """Sync dealbreaker CSV columns to the current evaluator config for notebook use."""
    return sync_dealbreaker_csv(config_yaml)


def preview_prompt(
    config_yaml: Path | str,
    *,
    seed: int | None = None,
    rng: random.Random | None = None,
    ignore_stale_calibration: bool = False,
) -> PreviewedPrompt:
    """
    Build one prompt using the same OpenSkill + shuffle path as production (read-only).

    Does not append to Parquet or call the LLM. Uses existing ``runs_parquet`` on disk
    if present so the preview matches what the next live round would look like.

    If ``ignore_stale_calibration`` is true, a ``calibration.yaml`` whose fingerprint no
    longer matches (e.g. after ``prompt.py`` edits) is still loaded — useful for notebooks.
    """
    yp = Path(config_yaml).resolve()
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    ensure_production_calibration_loaded(yp, ignore_stale_calibration=ignore_stale_calibration)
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
    ignore_stale_calibration: bool = False,
) -> PreparedLabelingRequest:
    """Return the full :class:`PreparedLabelingRequest` (for advanced notebook use)."""
    yp = Path(config_yaml).resolve()
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    ensure_production_calibration_loaded(yp, ignore_stale_calibration=ignore_stale_calibration)
    if rng is None:
        rng = random.Random(seed) if seed is not None else random.Random()
    return prepare_labeling_request(yp, fcfg, llm_cfg, paths, rng=rng)
