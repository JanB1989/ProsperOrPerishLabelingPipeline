"""Plackett–Luce: rebuild from ranking history, pair suggestions, N-tag pick, shuffle, rate updates."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import polars as pl
from openskill.models import PlackettLuce


@dataclass(frozen=True)
class OpenSkillState:
    model: PlackettLuce
    ratings: dict[str, Any]
    seen_pairs: set[tuple[str, str]]  # undirected, sorted (a, b) with a < b


def _key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _rating_for(model: PlackettLuce, ratings: dict[str, Any], tag: str) -> Any:
    if tag not in ratings:
        ratings[tag] = model.rating(name=tag)
    return ratings[tag]


def rebuild_ratings_from_runs(
    model: PlackettLuce,
    runs: pl.DataFrame,
    all_tags: list[str] | None = None,
    *,
    normalize_ranking_tags: Callable[[list[str]], list[str] | None] | None = None,
) -> dict[str, Any]:
    """
    Rebuild :class:`PlackettLuce` player ratings from a ranking-runs-style table.

    Expects one row per request with **parse_ok** true and **model_ranking_tags** a list
    (best first). Rows are applied in **round_index** order (then file order).

    If *normalize_ranking_tags* is set (e.g. map any location tag to one canonical tag per
    ``feature_hash``), it is applied before rating; rows that normalize to ``None`` or
    fewer than two tags are skipped.
    """
    ratings: dict[str, Any] = {}
    if all_tags is not None:
        for t in all_tags:
            _rating_for(model, ratings, t)
    if runs.is_empty() or "model_ranking_tags" not in runs.columns:
        return ratings
    r = runs.sort("round_index") if "round_index" in runs.columns else runs
    cols = r.columns
    for row in r.iter_rows(named=True):
        if "parse_ok" in cols and row.get("parse_ok") is not True:
            continue
        raw = row.get("model_ranking_tags")
        if not raw:
            continue
        tags = [str(x) for x in raw]
        if normalize_ranking_tags is not None:
            norm = normalize_ranking_tags(tags)
            if norm is None:
                continue
            tags = norm
        elif len(tags) < 2:
            continue
        if len(tags) < 2:
            continue
        team = [[_rating_for(model, ratings, t)] for t in tags]
        n = len(tags)
        ranked = model.rate(team, ranks=list(range(1, n + 1)))
        for t, (nr,) in zip(tags, ranked, strict=True):
            ratings[t] = nr
    return ratings


def build_seen_set_from_runs(
    runs: pl.DataFrame,
    *,
    normalize_ranking_tags: Callable[[list[str]], list[str] | None] | None = None,
) -> set[tuple[str, str]]:
    """
    Undirected pair keys (min,max) for every two tags that ever appeared in the same
    request with a valid ranking (heuristic: both appear in **model_ranking_tags**),
    and every ordered dominance pair implied by that list.

    Optional *normalize_ranking_tags* matches :func:`rebuild_ratings_from_runs`.
    """
    seen: set[tuple[str, str]] = set()
    if runs.is_empty() or "model_ranking_tags" not in runs.columns:
        return seen
    cols = runs.columns
    for row in runs.iter_rows(named=True):
        if "parse_ok" in cols and row.get("parse_ok") is not True:
            continue
        raw = row.get("model_ranking_tags")
        if not raw:
            continue
        tags = [str(x) for x in raw]
        if normalize_ranking_tags is not None:
            norm = normalize_ranking_tags(tags)
            if norm is None:
                continue
            tags = norm
        n = len(tags)
        for i in range(n):
            for j in range(i + 1, n):
                seen.add(_key(tags[i], tags[j]))
    return seen


def pair_suggestions(
    model: PlackettLuce,
    ratings: dict[str, Any],
    seen: set[tuple[str, str]],
    *,
    window_size: int,
) -> pl.DataFrame:
    """
    Uncertainty-first pair sampler: μ-order sliding window (size *window_size*),
    unseen pairs only, sorted by ``sigma_sum`` desc (primary: prefer uncertain players)
    then ``predict_draw`` desc (tiebreaker: prefer informative μ-close matches).

    Cold-start regime (any tag still at default σ) is automatic: any pair touching an
    unplayed tag has ``sigma_sum >= base_sigma + (<= base_sigma)``, which strictly beats
    any all-touched pair. Once the pool is fully warmed up, this degrades smoothly into
    "pick the noisiest remaining pair first", with ``predict_draw`` resolving ties.
    """
    if not ratings:
        return pl.DataFrame(
            {
                "suggestion_rank": [],
                "tag_a": [],
                "tag_b": [],
                "draw_prob": [],
                "sigma_sum": [],
            }
        )
    _sorted_tags = sorted(ratings.keys(), key=lambda t: (ratings[t].mu, t))
    _rows: list[dict] = []
    n = len(_sorted_tags)
    for i in range(n):
        for j in range(1, window_size + 1):
            if i + j >= n:
                break
            a, b = _sorted_tags[i], _sorted_tags[i + j]
            key = _key(a, b)
            if key in seen:
                continue
            ra, rb = ratings[a], ratings[b]
            draw_prob = model.predict_draw([[ra], [rb]])
            _rows.append(
                {
                    "tag_a": key[0],
                    "tag_b": key[1],
                    "draw_prob": draw_prob,
                    "mu_a": ra.mu,
                    "mu_b": rb.mu,
                    "ordinal_a": ra.ordinal(),
                    "ordinal_b": rb.ordinal(),
                    "sigma_sum": ra.sigma + rb.sigma,
                }
            )
    if not _rows:
        return pl.DataFrame(
            {
                "suggestion_rank": [],
                "tag_a": [],
                "tag_b": [],
                "draw_prob": [],
                "sigma_sum": [],
            }
        )
    return (
        pl.DataFrame(_rows)
        .sort(["sigma_sum", "draw_prob"], descending=[True, True])
        .with_row_index("suggestion_rank", offset=1)
    )


def pick_n_unique_tags(
    suggestions: pl.DataFrame,
    n: int,
    *,
    ordered_fallback: list[str],
) -> list[str]:
    """Walk pair suggestions (best first); add tags until *n* unique. Fill from *ordered_fallback*."""
    picked: list[str] = []
    sset: set[str] = set()
    if not suggestions.is_empty() and "tag_a" in suggestions.columns:
        for row in suggestions.iter_rows(named=True):
            for tag in (row.get("tag_a"), row.get("tag_b")):
                if tag and tag not in sset:
                    sset.add(tag)
                    picked.append(str(tag))
                    if len(picked) >= n:
                        return picked[:n]
    for t in ordered_fallback:
        if t not in sset:
            sset.add(t)
            picked.append(t)
            if len(picked) >= n:
                return picked[:n]
    return picked


def shuffled_presentation(tags: list[str], rng: random.Random) -> list[str]:
    """Return tags in a random line order (copy)."""
    out = list(tags)
    rng.shuffle(out)
    return out


def apply_n_way_ranking(
    model: PlackettLuce, ratings: dict[str, Any], best_to_worst: list[str]
) -> None:
    """Single Plackett–Luce update for a full ordering (first = best / rank 1)."""
    if len(best_to_worst) < 2:
        return
    team = [[_rating_for(model, ratings, t)] for t in best_to_worst]
    n = len(best_to_worst)
    ranked = model.rate(team, ranks=list(range(1, n + 1)))
    for t, (nr,) in zip(best_to_worst, ranked, strict=True):
        ratings[t] = nr


def add_implied_pairs_to_seen(seen: set[tuple[str, str]], best_to_worst: list[str]) -> None:
    """All dominance pairs in one N-way list are marked as seen (undirected)."""
    n = len(best_to_worst)
    for i in range(n):
        for j in range(i + 1, n):
            seen.add(_key(best_to_worst[i], best_to_worst[j]))
