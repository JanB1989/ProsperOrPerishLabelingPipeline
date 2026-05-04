"""Adaptive prompt size (N) controller for goods labeling.

The labeler is the bottleneck. Each LLM call yields one N-way ranking over ``N``
canonical tags, which is ``N*(N-1)/2`` pairwise comparisons of information. Larger
``N`` maximises information per call; smaller ``N`` maximises the LLM's thinking per
decision. The right ``N`` depends on how reliably the LLM agrees with the current
Plackett-Luce belief on the tags being compared.

Signal: per-canonical-tag **upset rate** computed over the last
``adaptive_history_rounds`` parseable rows of the ranking-runs Parquet. For each
ordered pair ``(ti, tj)`` in the LLM's ``model_ranking_tags`` (``ti`` placed above
``tj``):

- Concordant: ``mu(ti) >= mu(tj)`` (LLM agreed with model belief).
- Upset:      ``mu(ti) <  mu(tj)`` (LLM placed a lower-mu tag above a higher-mu tag).

Ties are neither. Aggregated per canonical tag:

- ``appearances``:  number of valid rounds the tag participated in.
- ``upset_rate``:   ``upsets / comparisons`` in ``[0, 1]`` (undefined for tags seen
  fewer than ``MIN_APPEARANCES_FOR_SIGNAL`` times).

Controller: once the prompt's candidate pool is picked, average the defined
``upset_rate``s over the candidates, map smoothly to ``N``:

- ``struggle = 0``    -> ``N = n_max``      (decisive, extract max pairwise info)
- ``struggle >= 0.5`` -> ``N = n_min``      (hardest pair drilled 1-on-1)

Cold-start branch: if any picked candidate has ``sigma == base_sigma`` (never
activated) **or** fewer than one candidate has the minimum-appearances history, use
``n_max`` to maximise pool coverage (matches the uncertainty-first sampler intent).

Fallback: if no history exists at all, use ``n_initial`` verbatim (matches legacy
static behaviour for the very first session rounds).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import polars as pl

MIN_APPEARANCES_FOR_SIGNAL = 3
"""Tags with fewer than this many historical appearances have undefined upset_rate."""


@dataclass(frozen=True)
class TagStats:
    """Per-canonical-tag rolling LLM-vs-mu-prior disagreement statistics."""

    appearances: int
    comparisons: int
    upsets: int

    @property
    def upset_rate(self) -> float | None:
        if self.comparisons <= 0 or self.appearances < MIN_APPEARANCES_FOR_SIGNAL:
            return None
        return self.upsets / self.comparisons


def per_tag_upset_stats(
    runs: pl.DataFrame,
    ratings: dict[str, Any],
    *,
    normalize_ranking_tags: Callable[[list[str]], list[str] | None] | None = None,
    window: int = 30,
) -> dict[str, TagStats]:
    """
    Compute per-canonical-tag upset stats over the last *window* parseable rows.

    *ratings* maps canonical tag -> OpenSkill rating (with ``.mu``). Rows missing
    ``model_ranking_tags`` or with ``parse_ok != True`` are skipped. Tags that
    normalise to a tag absent from *ratings* are skipped for that row.
    """
    empty: dict[str, TagStats] = {}
    if runs.is_empty() or "model_ranking_tags" not in runs.columns:
        return empty
    r = runs
    if "parse_ok" in r.columns:
        r = r.filter(pl.col("parse_ok") == True)  # noqa: E712
    if r.is_empty():
        return empty
    if "round_index" in r.columns:
        r = r.sort("round_index").tail(window)
    else:
        r = r.tail(window)

    mu_of: dict[str, float] = {t: float(v.mu) for t, v in ratings.items()}
    acc: dict[str, list[int]] = {}  # tag -> [appearances, comparisons, upsets]

    for row in r.iter_rows(named=True):
        raw = row.get("model_ranking_tags")
        if not raw:
            continue
        tags = [str(x) for x in raw]
        if normalize_ranking_tags is not None:
            norm = normalize_ranking_tags(tags)
            if norm is None:
                continue
            tags = norm
        tags = [t for t in tags if t in mu_of]
        n = len(tags)
        if n < 2:
            continue
        for i, ti in enumerate(tags):
            bucket = acc.setdefault(ti, [0, 0, 0])
            bucket[0] += 1
            mu_i = mu_of[ti]
            for j in range(n):
                if j == i:
                    continue
                tj = tags[j]
                mu_j = mu_of[tj]
                if mu_i == mu_j:
                    continue  # ties: neither concordant nor upset
                bucket[1] += 1
                placed_above = i < j  # ti outranks tj in the LLM's ordering
                if placed_above and mu_i < mu_j:
                    bucket[2] += 1
                elif not placed_above and mu_i > mu_j:
                    bucket[2] += 1
    return {t: TagStats(a, c, u) for t, (a, c, u) in acc.items()}


def _linear_n_from_struggle(struggle: float, *, n_min: int, n_max: int) -> int:
    """
    Map ``struggle in [0, 0.5]`` linearly to ``N in [n_max, n_min]``.

    struggle <= 0     -> n_max
    struggle >= 0.5   -> n_min
    in between        -> rounded linear interpolation
    """
    s = max(0.0, min(0.5, float(struggle)))
    frac = 1.0 - 2.0 * s  # 1.0 -> 0.0 as struggle goes 0 -> 0.5
    n = int(round(n_min + frac * (n_max - n_min)))
    return max(n_min, min(n_max, n))


def choose_prompt_size(
    candidate_pool: list[str],
    stats: dict[str, TagStats],
    ratings: dict[str, Any],
    *,
    n_min: int,
    n_initial: int,
    n_max: int,
    base_sigma: float,
) -> tuple[int, dict[str, Any]]:
    """
    Pick the adaptive prompt size ``N`` for the current round.

    Returns ``(N, debug)`` where ``debug`` carries the mode and raw numbers for
    logging: ``mode``, ``struggle`` (None outside adaptive mode), ``n_with_signal``,
    ``pool_size``, ``n_min``, ``n_max``, ``n_initial``.
    """
    pool_size = len(candidate_pool)
    debug: dict[str, Any] = {
        "mode": "fallback",
        "struggle": None,
        "n_with_signal": 0,
        "pool_size": pool_size,
        "n_min": n_min,
        "n_max": n_max,
        "n_initial": n_initial,
    }
    if pool_size < n_min:
        debug["mode"] = "fallback"
        return max(n_min, pool_size), debug

    any_at_base_sigma = any(
        t in ratings and abs(float(ratings[t].sigma) - base_sigma) < 1e-9
        for t in candidate_pool
    )
    if any_at_base_sigma:
        debug["mode"] = "cold-start"
        return min(n_max, pool_size), debug

    rates = [
        stats[t].upset_rate
        for t in candidate_pool
        if t in stats and stats[t].upset_rate is not None
    ]
    n_with_signal = len(rates)
    debug["n_with_signal"] = n_with_signal
    if n_with_signal < max(2, n_min):
        debug["mode"] = "fallback"
        return min(max(n_min, n_initial), n_max, pool_size), debug

    struggle = sum(rates) / n_with_signal
    n_adapt = _linear_n_from_struggle(struggle, n_min=n_min, n_max=n_max)
    debug["mode"] = "adaptive"
    debug["struggle"] = float(struggle)
    return min(n_adapt, pool_size), debug
