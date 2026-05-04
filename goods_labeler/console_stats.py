"""Compact OpenSkill leaderboard text for the labeling CLI."""

from __future__ import annotations

import statistics
from collections.abc import Callable
from typing import Any

import polars as pl
from openskill.models import PlackettLuce

from .openskill_state import rebuild_ratings_from_runs


def _baseline_plackett_luce_reference() -> tuple[float, float, float]:
    """
    Default mu, sigma, ordinal for a fresh ``PlackettLuce().rating()`` (openskill.me manual).

    Ordinal defaults to mu - 3*sigma (~0 with defaults mu=25, sigma=25/3).
    """
    r = PlackettLuce().rating()
    return (float(r.mu), float(r.sigma), float(r.ordinal()))


def count_parse_ok_runs(runs: pl.DataFrame) -> tuple[int, int]:
    """Return (rows_with_parse_ok_true, total_rows)."""
    if runs.is_empty() or "parse_ok" not in runs.columns:
        return (0, int(runs.height))
    ok = runs.filter(pl.col("parse_ok") == True)  # noqa: E712
    return (int(ok.height), int(runs.height))


def format_openskill_leaderboard(
    ratings: dict[str, Any],
    *,
    trade_good: str = "good",
    top_n: int = 10,
    bottom_m: int = 5,
) -> str:
    """Top *top_n* and bottom *bottom_m* tags by OpenSkill ordinal (higher = stronger)."""
    if not ratings:
        return "  (no ratings yet)"
    rows: list[tuple[str, float, float, float]] = []
    for tag, r in ratings.items():
        rows.append((str(tag), float(r.ordinal()), float(r.mu), float(r.sigma)))
    rows.sort(key=lambda x: (-x[1], x[0]))
    lines: list[str] = []
    lines.append(f"  top {top_n} by ordinal ({trade_good} skill):")
    for tag, ordv, mu, sig in rows[:top_n]:
        lines.append(f"    {tag:24s}  ord={ordv:8.3f}  mu={mu:7.3f}  sigma={sig:6.3f}")
    if bottom_m > 0 and len(rows) > top_n:
        lines.append(f"  bottom {bottom_m}:")
        for tag, ordv, mu, sig in rows[-bottom_m:]:
            lines.append(f"    {tag:24s}  ord={ordv:8.3f}  mu={mu:7.3f}  sigma={sig:6.3f}")
    return "\n".join(lines)


def ratings_from_production_runs(
    runs: pl.DataFrame,
    all_tags: tuple[str, ...],
    *,
    normalize_ranking_tags: Callable[[list[str]], list[str] | None] | None = None,
) -> dict[str, Any]:
    """Rebuild Plackett–Luce ratings from *runs* (production log)."""
    model = PlackettLuce()
    return rebuild_ratings_from_runs(
        model,
        runs,
        all_tags=list(all_tags),
        normalize_ranking_tags=normalize_ranking_tags,
    )


def openskill_progress_metrics(ratings: dict[str, Any]) -> dict[str, float]:
    """
    Session "how are we doing" numbers in one pass:

    - ``pool``: total canonical tags in the OpenSkill pool.
    - ``activated``: tags with ``sigma`` strictly less than the default ``PlackettLuce().rating().sigma``
      (i.e. seen in at least one ranked prompt).
    - ``coverage_pct``: activated / pool, 0..100.
    - ``median_sigma``, ``base_sigma``: raw and default sigma for reference.
    - ``sigma_reduction_pct``: ``(1 - median_sigma / base_sigma) * 100``; 0.0 when fresh,
      100.0 when fully certain.
    - ``top_tag`` / ``top_mmr``: current leader by ordinal (``mu - 3*sigma``), empty/NaN if empty pool.

    A "phase" string is not returned here because it's trivially derived from ``activated < pool``.
    """
    _, base_sigma, _ = _baseline_plackett_luce_reference()
    if not ratings:
        return {
            "pool": 0,
            "activated": 0,
            "coverage_pct": 0.0,
            "median_sigma": 0.0,
            "base_sigma": float(base_sigma),
            "sigma_reduction_pct": 0.0,
            "top_tag": "",
            "top_mmr": float("nan"),
        }
    sigmas = [float(r.sigma) for r in ratings.values()]
    activated = sum(1 for s in sigmas if s < base_sigma - 1e-9)
    pool = len(sigmas)
    med_sigma = statistics.median(sigmas)
    top_tag, top_mmr = max(
        ((str(t), float(r.ordinal())) for t, r in ratings.items()),
        key=lambda tm: tm[1],
    )
    return {
        "pool": pool,
        "activated": activated,
        "coverage_pct": 100.0 * activated / pool,
        "median_sigma": float(med_sigma),
        "base_sigma": float(base_sigma),
        "sigma_reduction_pct": 100.0 * (1.0 - med_sigma / base_sigma),
        "top_tag": top_tag,
        "top_mmr": top_mmr,
    }


def format_openskill_progress_line(ratings: dict[str, Any]) -> str:
    """One-line session progress string; see :func:`openskill_progress_metrics` for fields."""
    m = openskill_progress_metrics(ratings)
    if m["pool"] == 0:
        return "  progress  (no ratings yet)"
    phase = "cold-start" if m["activated"] < m["pool"] else "calibration"
    return (
        "  progress  "
        f"coverage={int(m['activated'])}/{int(m['pool'])} ({m['coverage_pct']:.1f}%)  "
        f"sigma_median={m['median_sigma']:.3f}/{m['base_sigma']:.3f} "
        f"(reduced {m['sigma_reduction_pct']:.1f}%)  "
        f"phase={phase}  "
        f"top={m['top_tag']}(mmr={m['top_mmr']:.2f})"
    )


def format_openskill_distribution_metrics(ratings: dict[str, Any]) -> str:
    """
    Pool-wide ordinal/sigma stats plus a short stability note from OpenSkill docs.

    OpenSkill manual: sigma is uncertainty; it usually shrinks after informative matches.
    Ordinal defaults to mu - 3*sigma. No single official convergence cutoff.
    """
    if not ratings:
        return "  distribution: (no ratings)"

    base_mu, base_sigma, base_ord = _baseline_plackett_luce_reference()
    ords: list[float] = []
    sigmas: list[float] = []
    mus: list[float] = []
    for r in ratings.values():
        ords.append(float(r.ordinal()))
        sigmas.append(float(r.sigma))
        mus.append(float(r.mu))

    n = len(ords)
    n_at_base_ord = sum(1 for o in ords if abs(o - base_ord) < 1e-5)
    n_at_default_prior = sum(
        1
        for mu, sig in zip(mus, sigmas, strict=True)
        if abs(mu - base_mu) < 1e-5 and abs(sig - base_sigma) < 1e-4
    )
    mean_ord = statistics.fmean(ords)
    pstdev_ord = statistics.pstdev(ords) if n > 1 else 0.0
    mean_sigma = statistics.fmean(sigmas)
    median_sigma = statistics.median(sigmas)

    lines = [
        f"  distribution: n_tags={n}  "
        f"at_default_prior(mu={base_mu:g},sigma~{base_sigma:.4f})={n_at_default_prior}  "
        f"at_base_ordinal(~{base_ord:.4f})={n_at_base_ord}",
        f"  ordinal: mean={mean_ord:.4f}  pstdev={pstdev_ord:.4f}",
        f"  sigma: mean={mean_sigma:.4f}  median={median_sigma:.4f}  "
        f"(lower sigma => model more certain; see openskill.me manual)",
        "  stability (docs): track mu and sigma over time; ordinal defaults to mu - 3*sigma.",
        "              No official stop rule - use median sigma, calibration, and task-specific tolerance.",
    ]
    return "\n".join(lines)
