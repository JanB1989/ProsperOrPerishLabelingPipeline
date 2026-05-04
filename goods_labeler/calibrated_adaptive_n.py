"""Prompt size *N* from calibration curve × per-pool contention (no fixed thresholds)."""

from __future__ import annotations

from typing import Any

from openskill.models import PlackettLuce

from .calibration import CalibrationResult


def _pairs_per_call(n: int) -> int:
    return n * (n - 1) // 2 if n >= 2 else 0


def _mean_pair_contention(
    tags: list[str],
    ratings: dict[str, Any],
    model: PlackettLuce,
    *,
    base_sigma: float,
) -> float:
    """
    Mean over unordered pairs in *tags* of
    ``(sigma_a + sigma_b) / (2 * base_sigma) * predict_draw([[ra],[rb]])``.
    """
    n = len(tags)
    if n < 2:
        return 0.0
    s = 0.0
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = tags[i], tags[j]
            if a not in ratings or b not in ratings:
                continue
            ra, rb = ratings[a], ratings[b]
            sig = (float(ra.sigma) + float(rb.sigma)) / (2.0 * max(base_sigma, 1e-9))
            pd = float(model.predict_draw([[ra], [rb]]))
            s += sig * pd
            c += 1
    return (s / c) if c else 0.0


def choose_prompt_size_calibrated(
    candidate_pool: list[str],
    ratings: dict[str, Any],
    model: PlackettLuce,
    calibration: CalibrationResult,
    *,
    n_min: int,
    n_max: int,
    base_sigma: float,
    alpha: float | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    Pick *N* = ``k`` in ``[n_min, n_max]`` maximising
    ``pairs_per_call(k) * fidelity(k)^alpha * contention(k) / latency(k)``.

    *candidate_pool* is already ordered (best suggestions first); we evaluate prefixes
    ``pool[:k]`` for each *k*.
    """
    a = float(calibration.alpha if alpha is None else alpha)
    pool_size = len(candidate_pool)
    debug: dict[str, Any] = {
        "mode": "calibrated",
        "pool_size": pool_size,
        "n_min": n_min,
        "n_max": n_max,
        "alpha": a,
        "scores": {},
        "fidelities": {},
        "contentions": {},
        "latencies": {},
    }
    if pool_size < n_min:
        debug["mode"] = "calibrated_fallback"
        return max(2, pool_size), debug

    best_k = n_min
    best_score = -1.0
    scores: dict[int, float] = {}
    for k in range(n_min, min(n_max, pool_size) + 1):
        prefix = candidate_pool[:k]
        fid = max(1e-6, min(1.0, calibration.fidelity_for_n(k)))
        lat = max(calibration.latency_mean_for_n(k), 0.5)
        cont = max(1e-6, _mean_pair_contention(prefix, ratings, model, base_sigma=base_sigma))
        p = _pairs_per_call(k)
        score = p * (fid**a) * cont / lat
        scores[k] = score
        debug["fidelities"][k] = fid
        debug["contentions"][k] = cont
        debug["latencies"][k] = lat
        if score > best_score or (abs(score - best_score) < 1e-12 and k < best_k):
            best_score = score
            best_k = k
    debug["scores"] = scores
    debug["k_chosen"] = best_k
    debug["best_score"] = best_score
    debug["fidelity_k"] = debug["fidelities"].get(best_k)
    debug["contention_k"] = debug["contentions"].get(best_k)
    debug["latency_k"] = debug["latencies"].get(best_k)
    return best_k, debug


def cold_start_any_default_sigma(
    candidate_pool: list[str],
    ratings: dict[str, Any],
    *,
    base_sigma: float,
) -> bool:
    """True if any tag in *candidate_pool* is still at default prior σ (never updated)."""
    for t in candidate_pool:
        if t in ratings and abs(float(ratings[t].sigma) - base_sigma) < 1e-9:
            return True
    return False
