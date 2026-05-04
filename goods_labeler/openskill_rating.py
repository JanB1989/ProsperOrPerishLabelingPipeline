"""One conservative skill number per OpenSkill player (feature combination / canonical tag)."""

from __future__ import annotations

from typing import Any

# Plackett–Luce default: ``Rating.ordinal()`` is ``mu - MMR_K * sigma`` (openskill.me).
MMR_K = 3.0


def mmr_from_mu_sigma(mu: float, sigma: float, *, k: float = MMR_K) -> float:
    """
    **MMR** for leaderboard ordering: ``mu - k * sigma`` (higher = stronger).

    With default ``k``, this matches ``rating.ordinal()`` from OpenSkill and the
    goods labeler CLI leaderboard. Each **feature combination** has one canonical
    ``location_tag`` player → one ``(mu, sigma)`` → one **MMR**.
    """
    return float(mu) - float(k) * float(sigma)


def mmr_from_rating(rating: Any, *, k: float = MMR_K) -> float:
    """Same as :func:`mmr_from_mu_sigma` using the rating object's ``mu`` and ``sigma``."""
    return mmr_from_mu_sigma(float(rating.mu), float(rating.sigma), k=k)
