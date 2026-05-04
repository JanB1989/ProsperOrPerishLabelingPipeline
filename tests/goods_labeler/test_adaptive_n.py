"""Unit tests for the adaptive prompt-size (N) controller.

The controller maps each round's candidate pool to an ``N in [n_min, n_max]`` based on
how much the LLM historically disagrees with the current mu-prior on those tags. These
tests pin the four branches explicitly documented in
:mod:`goods_labeler.adaptive_n`: cold-start, adaptive-high, adaptive-low,
adaptive-mid, and fallback (no history).
"""

from __future__ import annotations

import polars as pl
from openskill.models import PlackettLuce

from goods_labeler.adaptive_n import (
    MIN_APPEARANCES_FOR_SIGNAL,
    choose_prompt_size,
    per_tag_upset_stats,
)


BASE_SIGMA = 25.0 / 3.0


def _warmed_rating(model: PlackettLuce, mu: float, name: str):
    # Any mu different from 25.0 plus a sigma dropped below base_sigma.
    return model.rating(mu=mu, sigma=5.0, name=name)


def _mk_ratings_with_spread(n: int = 6):
    """Return a ``dict[tag -> rating]`` where every rating is already warmed up
    (sigma strictly below base_sigma) and mus span a clear ordering."""
    model = PlackettLuce()
    ratings = {}
    for i in range(n):
        name = f"tag_{i:02d}"
        mu = 20.0 + float(i)  # strictly increasing
        ratings[name] = _warmed_rating(model, mu, name)
    return ratings


def _synth_runs(rounds: list[list[str]]) -> pl.DataFrame:
    """Build a ranking-runs-style frame from a list of LLM rankings."""
    rows = []
    for i, order in enumerate(rounds):
        rows.append(
            {
                "round_index": i,
                "parse_ok": True,
                "model_ranking_tags": list(order),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "round_index": pl.Int64,
            "parse_ok": pl.Boolean,
            "model_ranking_tags": pl.List(pl.Utf8),
        },
    )


def test_cold_start_forces_max_when_any_candidate_untouched():
    model = PlackettLuce()
    ratings = _mk_ratings_with_spread(n=6)
    # Override one to be untouched (sigma == base).
    ratings["tag_03"] = model.rating(name="tag_03")
    pool = list(ratings.keys())
    n, dbg = choose_prompt_size(
        pool,
        stats={},
        ratings=ratings,
        n_min=2,
        n_initial=5,
        n_max=11,
        base_sigma=BASE_SIGMA,
    )
    assert dbg["mode"] == "cold-start"
    assert n == min(11, len(pool))


def test_fallback_when_no_history_exists():
    ratings = _mk_ratings_with_spread(n=6)
    pool = list(ratings.keys())
    runs = pl.DataFrame(
        schema={
            "round_index": pl.Int64,
            "parse_ok": pl.Boolean,
            "model_ranking_tags": pl.List(pl.Utf8),
        }
    )
    stats = per_tag_upset_stats(runs, ratings, window=30)
    assert stats == {}
    n, dbg = choose_prompt_size(
        pool,
        stats,
        ratings=ratings,
        n_min=2,
        n_initial=5,
        n_max=11,
        base_sigma=BASE_SIGMA,
    )
    assert dbg["mode"] == "fallback"
    assert n == 5  # initial, clamped to pool size


def test_high_struggle_shrinks_to_min():
    """LLM returns the exact reverse of the mu ordering every round.

    Every pairwise LLM ordering is an upset, so upset_rate per tag == 1.0 -> struggle=1.0
    -> N clamped to n_min.
    """
    ratings = _mk_ratings_with_spread(n=6)
    # LLM emits mu-ASCENDING (lowest mu placed first); every pair is an upset.
    reversed_order = sorted(ratings.keys(), key=lambda t: ratings[t].mu)
    runs = _synth_runs([reversed_order] * max(MIN_APPEARANCES_FOR_SIGNAL + 1, 5))
    stats = per_tag_upset_stats(runs, ratings, window=30)
    assert all(s.upset_rate == 1.0 for s in stats.values())
    n, dbg = choose_prompt_size(
        list(ratings.keys()),
        stats,
        ratings=ratings,
        n_min=2,
        n_initial=5,
        n_max=11,
        base_sigma=BASE_SIGMA,
    )
    assert dbg["mode"] == "adaptive"
    assert dbg["struggle"] == 1.0
    assert n == 2


def test_low_struggle_expands_to_max():
    """LLM returns the mu-descending order every round -> 0 upsets -> N = n_max."""
    ratings = _mk_ratings_with_spread(n=12)  # pool >= n_max so clamp doesn't bite
    mu_desc = sorted(ratings.keys(), key=lambda t: -ratings[t].mu)
    runs = _synth_runs([mu_desc] * max(MIN_APPEARANCES_FOR_SIGNAL + 1, 5))
    stats = per_tag_upset_stats(runs, ratings, window=30)
    assert all(s.upset_rate == 0.0 for s in stats.values())
    n, dbg = choose_prompt_size(
        list(ratings.keys()),
        stats,
        ratings=ratings,
        n_min=2,
        n_initial=5,
        n_max=11,
        base_sigma=BASE_SIGMA,
    )
    assert dbg["mode"] == "adaptive"
    assert dbg["struggle"] == 0.0
    assert n == 11


def test_mid_struggle_interpolates_inside_bounds():
    """Alternate concordant and reversed rounds -> upset_rate ~ 0.5 -> N == n_min.

    To hit the interior, mix an all-concordant stretch with a smaller all-reversed one
    so mean upset_rate lands between 0 and 0.5.
    """
    ratings = _mk_ratings_with_spread(n=6)
    mu_desc = sorted(ratings.keys(), key=lambda t: -ratings[t].mu)
    reversed_order = list(reversed(mu_desc))
    # 3 decisive rounds + 1 reversed round -> upset_rate ~ 0.25.
    runs = _synth_runs([mu_desc] * 3 + [reversed_order])
    stats = per_tag_upset_stats(runs, ratings, window=30)
    rates = [s.upset_rate for s in stats.values() if s.upset_rate is not None]
    assert rates and all(0.0 < r < 0.5 for r in rates)
    n, dbg = choose_prompt_size(
        list(ratings.keys()),
        stats,
        ratings=ratings,
        n_min=2,
        n_initial=5,
        n_max=11,
        base_sigma=BASE_SIGMA,
    )
    assert dbg["mode"] == "adaptive"
    assert 2 < n < 11


def test_window_respected():
    """Only the tail ``window`` rounds contribute to stats."""
    ratings = _mk_ratings_with_spread(n=6)
    mu_desc = sorted(ratings.keys(), key=lambda t: -ratings[t].mu)
    reversed_order = list(reversed(mu_desc))
    # 5 old reversed rounds followed by 5 fresh concordant rounds; window=5
    # should see only the concordant tail.
    runs = _synth_runs([reversed_order] * 5 + [mu_desc] * 5)
    stats = per_tag_upset_stats(runs, ratings, window=5)
    for s in stats.values():
        assert s.upset_rate == 0.0


def test_min_appearances_guard_excludes_short_history_tags():
    ratings = _mk_ratings_with_spread(n=4)
    mu_desc = sorted(ratings.keys(), key=lambda t: -ratings[t].mu)
    # Single round -> every tag has appearances=1 < MIN_APPEARANCES_FOR_SIGNAL.
    runs = _synth_runs([mu_desc])
    stats = per_tag_upset_stats(runs, ratings, window=30)
    assert stats and all(s.upset_rate is None for s in stats.values())
    n, dbg = choose_prompt_size(
        list(ratings.keys()),
        stats,
        ratings=ratings,
        n_min=2,
        n_initial=5,
        n_max=11,
        base_sigma=BASE_SIGMA,
    )
    # No candidate has a defined upset_rate -> fallback to n_initial (clamped to pool).
    assert dbg["mode"] == "fallback"
    assert n == min(5, len(ratings))
