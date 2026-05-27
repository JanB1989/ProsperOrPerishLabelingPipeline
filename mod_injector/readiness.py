"""Readiness checks for exporting a good into the generated mod."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from openskill.models import PlackettLuce

from feature_generation.baseline_parquet import add_feature_hash_to_locations
from feature_generation.config import load_feature_generator_config
from goods_labeler.canonical_features import feature_canonical_maps_from_frame
from goods_labeler.config import load_labeling_config
from goods_labeler.openskill_state import rebuild_ratings_from_runs
from goods_labeler.persist import load_runs


@dataclass(frozen=True)
class GoodReadiness:
    trade_good: str
    ready: bool
    reason: str
    runs_path: Path
    results_path: Path
    parse_ok_runs: int
    total_runs: int
    activated_tags: int
    pool_tags: int


def check_good_readiness(
    *,
    trade_good: str,
    evaluator_config: Path,
    baseline: pl.DataFrame,
    allowed_unactivated_tags: Collection[str] = (),
) -> GoodReadiness:
    """Return whether a good has completed enough labeling to export real MMRs."""
    lp = load_labeling_config(evaluator_config)
    fgc = load_feature_generator_config(evaluator_config)

    base_cols = list(
        dict.fromkeys(
            [
                "location_tag",
                *fgc.source_columns,
                *fgc.dealbreaker_columns,
                *fgc.raw_good_protection_read_columns,
            ]
        )
    )
    hashed = add_feature_hash_to_locations(
        baseline.select([c for c in base_cols if c in baseline.columns]),
        fgc,
        hash_column="feature_hash",
        exclude_dealbreakers=True,
    )
    fc = feature_canonical_maps_from_frame(hashed)
    pool_tags = len(fc.canonical_tags)
    if pool_tags < 2:
        return GoodReadiness(
            trade_good=trade_good,
            ready=False,
            reason=f"labeling pool has only {pool_tags} canonical tag(s)",
            runs_path=lp.runs_parquet,
            results_path=lp.results_parquet,
            parse_ok_runs=0,
            total_runs=0,
            activated_tags=0,
            pool_tags=pool_tags,
        )

    if not lp.runs_parquet.is_file():
        return GoodReadiness(
            trade_good=trade_good,
            ready=False,
            reason=f"missing production runs parquet: {lp.runs_parquet}",
            runs_path=lp.runs_parquet,
            results_path=lp.results_parquet,
            parse_ok_runs=0,
            total_runs=0,
            activated_tags=0,
            pool_tags=pool_tags,
        )

    runs = load_runs(lp.runs_parquet)
    total_runs = int(runs.height)
    parse_ok_runs = (
        int(runs.filter(pl.col("parse_ok") == True).height)  # noqa: E712
        if "parse_ok" in runs.columns
        else 0
    )
    if total_runs == 0:
        reason = f"production runs parquet is empty: {lp.runs_parquet}"
    elif parse_ok_runs == 0:
        reason = f"no parse-ok production runs in {lp.runs_parquet}"
    else:
        reason = ""
    if reason:
        return GoodReadiness(
            trade_good=trade_good,
            ready=False,
            reason=reason,
            runs_path=lp.runs_parquet,
            results_path=lp.results_parquet,
            parse_ok_runs=parse_ok_runs,
            total_runs=total_runs,
            activated_tags=0,
            pool_tags=pool_tags,
        )

    model = PlackettLuce()
    ratings = rebuild_ratings_from_runs(
        model,
        runs,
        all_tags=list(fc.canonical_tags),
        normalize_ranking_tags=fc.normalize_ranking_tags,
    )
    base_sigma = float(model.rating().sigma)
    activated_tags = {
        tag for tag, rating in ratings.items() if float(rating.sigma) < base_sigma - 1e-9
    }
    activated = len(activated_tags)
    unactivated_tags = set(fc.canonical_tags) - activated_tags
    unexpected_unactivated = unactivated_tags - set(allowed_unactivated_tags)
    if unexpected_unactivated:
        sample = ", ".join(sorted(unexpected_unactivated)[:5])
        return GoodReadiness(
            trade_good=trade_good,
            ready=False,
            reason=(
                f"labeling not complete: activated {activated}/{pool_tags} canonical tags"
                f"; unactivated {sample}"
            ),
            runs_path=lp.runs_parquet,
            results_path=lp.results_parquet,
            parse_ok_runs=parse_ok_runs,
            total_runs=total_runs,
            activated_tags=activated,
            pool_tags=pool_tags,
        )

    if not lp.results_parquet.is_file():
        return GoodReadiness(
            trade_good=trade_good,
            ready=False,
            reason=f"missing label results parquet: {lp.results_parquet}",
            runs_path=lp.runs_parquet,
            results_path=lp.results_parquet,
            parse_ok_runs=parse_ok_runs,
            total_runs=total_runs,
            activated_tags=activated,
            pool_tags=pool_tags,
        )

    return GoodReadiness(
        trade_good=trade_good,
        ready=True,
        reason="ready",
        runs_path=lp.runs_parquet,
        results_path=lp.results_parquet,
        parse_ok_runs=parse_ok_runs,
        total_runs=total_runs,
        activated_tags=activated,
        pool_tags=pool_tags,
    )
