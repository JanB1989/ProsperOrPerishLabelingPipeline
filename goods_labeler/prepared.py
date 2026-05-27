"""Build one goods ranking prompt (OpenSkill + shuffle) without calling the LLM."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from openskill.models import PlackettLuce

from feature_generation.config import FeatureGeneratorConfig
from feature_generation.baseline_parquet import add_feature_hash_to_locations
from llm_client.config import LabelingModelConfig

from . import session_context as _session_calibration
from .adaptive_n import choose_prompt_size, per_tag_upset_stats
from .calibrated_adaptive_n import choose_prompt_size_calibrated, cold_start_any_default_sigma
from .canonical_features import FeatureCanonicalMaps, feature_canonical_maps_from_frame
from .config import LabelingPaths
from .openskill_state import (
    build_seen_set_from_runs,
    pick_n_unique_tags,
    pair_suggestions,
    rebuild_ratings_from_runs,
    shuffled_presentation,
)
from .persist import load_runs
from .prompt_loader import load_prompt_module


@dataclass(frozen=True)
class PreparedLabelingRequest:
    """Fetches OpenSkill, builds **messages**; ``shuff_tags`` is the line order shown to the model."""

    messages: list[dict[str, str]]
    n: int
    shuff_tags: list[str]
    shuffled_input_hashes: list[int]
    hash_seed: int
    """Canonical ``location_tag`` per ``feature_hash`` (OpenSkill player ids); sorted."""
    all_tags: tuple[str, ...]
    """Maps baseline rows to hashes; normalizes legacy ``model_ranking_tags`` on rebuild."""
    feature_canonical_maps: FeatureCanonicalMaps
    """SHA-256 (hex) of a canonical encoding of *messages* (for stability provenance)."""
    prompt_sha256: str
    """Feature hash per location tag for this prompt's options (shuffled line order)."""
    picked_tag_feature_hash: dict[str, int]
    """Adaptive prompt-size controller metrics; see :mod:`goods_labeler.adaptive_n`."""
    adaptive_n_debug: dict[str, Any]


def _fingerprint_messages(messages: list[dict[str, str]]) -> str:
    s = "\n---\n".join(f"{m.get('role', '')}:\n{m.get('content', '')}" for m in messages)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_labeling_pool(
    config_yaml: Path,
    fcfg: FeatureGeneratorConfig,
    paths: LabelingPaths,
    *,
    baseline: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, FeatureCanonicalMaps, list[str], dict[str, int]]:
    """Load the exact eligible feature-hash pool used by production labeling."""
    bp = paths.baseline_parquet
    if baseline is None and not bp.is_file():
        raise FileNotFoundError(f"baseline_parquet not found: {bp}")
    need_cols = list(
        dict.fromkeys(
            [
                "location_tag",
                *fcfg.source_columns,
                *fcfg.dealbreaker_columns,
                *fcfg.raw_good_protection_read_columns,
            ]
        )
    )
    if baseline is not None:
        df0 = baseline.select([c for c in need_cols if c in baseline.columns])
    else:
        df0 = pl.read_parquet(bp, columns=need_cols)
    missing = [c for c in need_cols if c not in df0.columns]
    if missing:
        raise ValueError(f"{bp}: missing columns {missing}; have {df0.columns}")
    df = add_feature_hash_to_locations(
        df0,
        config_yaml,
        hash_column="feature_hash",
        exclude_dealbreakers=True,
    )
    fc = feature_canonical_maps_from_frame(df)
    all_tags = list(fc.canonical_tags)
    tmap = fc.canonical_tag_to_hash
    return df, fc, all_tags, tmap


def _load_baseline_for_prompt(
    config_yaml: Path,
    fcfg: FeatureGeneratorConfig,
    paths: LabelingPaths,
) -> tuple[pl.DataFrame, FeatureCanonicalMaps, list[str], dict[str, int]]:
    return load_labeling_pool(config_yaml, fcfg, paths)


def build_static_ranking_request(
    config_yaml: Path,
    fcfg: FeatureGeneratorConfig,
    llm_cfg: LabelingModelConfig,
    paths: LabelingPaths,
    *,
    rng: random.Random,
    shuffled_tags: list[str],
    baseline: pl.DataFrame | None = None,
) -> PreparedLabelingRequest:
    """
    Build one ranking prompt for an explicit tag order (no OpenSkill sampling).

    *shuffled_tags* is the line order shown to the model (length = *n*). ``llm_cfg`` is
    accepted for API symmetry; static prompts do not depend on adaptive bounds.
    """
    _ = (llm_cfg, rng)  # shuffle order is caller-owned; rng kept for API symmetry
    df, fc, all_tags, tmap = load_labeling_pool(config_yaml, fcfg, paths, baseline=baseline)
    shuf = list(shuffled_tags)
    n = len(shuf)
    if n < 2:
        raise ValueError("build_static_ranking_request needs at least 2 tags")
    bad = [t for t in shuf if t not in tmap]
    if bad:
        raise KeyError(f"tags not in baseline pool: {bad[:5]!r}")
    hashes = [tmap[tag] for tag in shuf]
    prompt_mod = load_prompt_module(paths.config_dir)
    user = prompt_mod.build_user_message(
        n=n,
        shuffled_tags=shuf,
        df=df,
        features=fcfg,
        trade_good=paths.trade_good,
    )
    messages = [
        {"role": "system", "content": prompt_mod.system_message()},
        {"role": "user", "content": user},
    ]
    return PreparedLabelingRequest(
        messages=messages,
        n=n,
        shuff_tags=shuf,
        shuffled_input_hashes=hashes,
        hash_seed=fcfg.hash_seed,
        all_tags=tuple(all_tags),
        feature_canonical_maps=fc,
        prompt_sha256=_fingerprint_messages(messages),
        picked_tag_feature_hash=dict(zip(shuf, hashes, strict=True)),
        adaptive_n_debug={"mode": "static"},
    )


def prepare_labeling_request(
    config_yaml: Path,
    fcfg: FeatureGeneratorConfig,
    llm_cfg: LabelingModelConfig,
    paths: LabelingPaths,
    *,
    rng: random.Random,
    baseline: pl.DataFrame | None = None,
) -> PreparedLabelingRequest:
    """
    One OpenSkill pick + one shuffle + user/system messages. No HTTP.
    *paths* is a :class:`LabelingPaths` (has ``runs_parquet``).
    """
    n_initial = llm_cfg.candidates_per_prompt
    n_min = llm_cfg.candidates_per_prompt_min
    n_max = llm_cfg.candidates_per_prompt_max
    df, fc, all_tags, tmap = load_labeling_pool(config_yaml, fcfg, paths, baseline=baseline)
    norm = fc.normalize_ranking_tags

    runs = load_runs(paths.runs_parquet)
    model = PlackettLuce()
    ratings = rebuild_ratings_from_runs(
        model, runs, all_tags=all_tags, normalize_ranking_tags=norm
    )
    allowed = set(tmap.keys())
    ratings = {t: r for t, r in ratings.items() if t in allowed}
    seen = {
        k
        for k in build_seen_set_from_runs(runs, normalize_ranking_tags=norm)
        if k[0] in allowed and k[1] in allowed
    }
    m_sorted = sorted(all_tags, key=lambda t: (ratings[t].mu, t))
    sug = pair_suggestions(
        model, ratings, seen, window_size=paths.openskill_window_size
    )
    candidate_pool = pick_n_unique_tags(sug, n_max, ordered_fallback=m_sorted)
    if len(candidate_pool) < n_min:
        raise ValueError(
            f"not enough unique locations for a minimum-size prompt (need {n_min}, "
            f"got {len(candidate_pool)}; pool has {len(all_tags)} tags)"
        )
    base_sigma = float(PlackettLuce().rating().sigma)
    stats = per_tag_upset_stats(
        runs,
        ratings,
        normalize_ranking_tags=norm,
        window=llm_cfg.adaptive_history_rounds,
    )
    cal, use_cal = _session_calibration.get_production_calibration()
    if cold_start_any_default_sigma(candidate_pool, ratings, base_sigma=base_sigma):
        n = min(n_max, len(candidate_pool))
        adaptive_debug = {
            "mode": "cold-start",
            "pool_size": len(candidate_pool),
            "n_min": n_min,
            "n_max": n_max,
        }
    elif use_cal and cal is not None and cal.per_n:
        model_pl = PlackettLuce()
        n, adaptive_debug = choose_prompt_size_calibrated(
            candidate_pool,
            ratings,
            model_pl,
            cal,
            n_min=n_min,
            n_max=n_max,
            base_sigma=base_sigma,
            alpha=cal.alpha,
        )
    else:
        n, adaptive_debug = choose_prompt_size(
            candidate_pool,
            stats,
            ratings,
            n_min=n_min,
            n_initial=n_initial,
            n_max=n_max,
            base_sigma=base_sigma,
        )
    picked = candidate_pool[:n]
    shuf = shuffled_presentation(picked, rng)
    bad = [t for t in shuf if t not in tmap]
    if bad:
        rp = paths.runs_parquet
        raise KeyError(
            f"OpenSkill picked tags not in baseline ({bad[:3]!r}…): stale history in {rp}? "
            f"Set reset_data: true in config or run: python -m goods_labeler --reset-data"
        )
    hashes = [tmap[tag] for tag in shuf]
    prompt_mod = load_prompt_module(paths.config_dir)
    user = prompt_mod.build_user_message(
        n=n,
        shuffled_tags=shuf,
        df=df,
        features=fcfg,
        trade_good=paths.trade_good,
    )
    messages = [
        {"role": "system", "content": prompt_mod.system_message()},
        {"role": "user", "content": user},
    ]
    return PreparedLabelingRequest(
        messages=messages,
        n=n,
        shuff_tags=shuf,
        shuffled_input_hashes=hashes,
        hash_seed=fcfg.hash_seed,
        all_tags=tuple(all_tags),
        feature_canonical_maps=fc,
        prompt_sha256=_fingerprint_messages(messages),
        picked_tag_feature_hash=dict(zip(shuf, hashes, strict=True)),
        adaptive_n_debug=adaptive_debug,
    )
