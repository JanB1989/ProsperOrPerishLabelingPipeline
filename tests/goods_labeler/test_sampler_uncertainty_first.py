"""Regression tests for the uncertainty-first pair sampler.

The sampler's primary objective is "activate unplayed canonical tags first"
so the OpenSkill pool covers the whole feature-combination space as quickly
as possible. These tests pin that invariant and guard against a regression
to the old ``predict_draw``-primary sort (which preferred already-touched
near-μ pairs over genuinely uncertain ones).
"""

from __future__ import annotations

import math

from openskill.models import PlackettLuce

from goods_labeler.openskill_state import (
    add_implied_pairs_to_seen,
    apply_n_way_ranking,
    pair_suggestions,
    pick_n_unique_tags,
)


BASE_SIGMA = 25.0 / 3.0  # openskill default: mu=25, sigma=25/3


def _make_pool(model: PlackettLuce, *, n_untouched: int, n_touched: int) -> dict:
    ratings = {}
    for i in range(n_untouched):
        name = f"u_{i:03d}"
        ratings[name] = model.rating(name=name)
    for i in range(n_touched):
        name = f"t_{i:03d}"
        ratings[name] = model.rating(name=name)
    touched = [n for n in ratings if n.startswith("t_")]
    # Run a handful of 5-way ranked updates among touched tags so their sigma drops.
    for start in range(0, len(touched), 5):
        group = touched[start : start + 5]
        if len(group) < 2:
            break
        apply_n_way_ranking(model, ratings, group)
    return ratings


def test_top_pair_is_untouched_vs_untouched():
    model = PlackettLuce()
    ratings = _make_pool(model, n_untouched=10, n_touched=10)
    sug = pair_suggestions(model, ratings, seen=set(), window_size=5)
    assert not sug.is_empty()
    top = sug.row(0, named=True)
    a, b = top["tag_a"], top["tag_b"]
    assert a.startswith("u_") and b.startswith("u_"), (
        f"expected untouched pair on top, got ({a}, {b}); sigma_sum={top['sigma_sum']}"
    )
    assert math.isclose(top["sigma_sum"], 2 * BASE_SIGMA, abs_tol=1e-9)


def test_pick_n_returns_all_untouched_during_cold_start():
    model = PlackettLuce()
    ratings = _make_pool(model, n_untouched=10, n_touched=10)
    m_sorted = sorted(ratings.keys(), key=lambda t: (ratings[t].mu, t))
    sug = pair_suggestions(model, ratings, seen=set(), window_size=5)
    picked = pick_n_unique_tags(sug, 5, ordered_fallback=m_sorted)
    assert len(picked) == 5
    for t in picked:
        assert t.startswith("u_"), f"{t} should be untouched (sigma == base)"
        assert math.isclose(ratings[t].sigma, BASE_SIGMA, abs_tol=1e-9)


def test_next_prompt_still_prefers_remaining_untouched():
    """After consuming 5 untouched tags in one prompt, the next suggestion
    batch must still put remaining-untouched pairs above the warmed-up pool."""
    model = PlackettLuce()
    ratings = _make_pool(model, n_untouched=10, n_touched=10)
    seen: set[tuple[str, str]] = set()
    m_sorted = sorted(ratings.keys(), key=lambda t: (ratings[t].mu, t))
    sug = pair_suggestions(model, ratings, seen, window_size=5)
    picked = pick_n_unique_tags(sug, 5, ordered_fallback=m_sorted)
    assert all(t.startswith("u_") for t in picked)
    apply_n_way_ranking(model, ratings, picked)
    add_implied_pairs_to_seen(seen, picked)

    sug2 = pair_suggestions(model, ratings, seen, window_size=5)
    assert not sug2.is_empty()
    top2 = sug2.row(0, named=True)
    # Remaining untouched tags (5 of them) should still dominate the sort.
    assert top2["tag_a"].startswith("u_") and top2["tag_b"].startswith("u_"), (
        f"regression: after one prompt the sampler stopped preferring untouched tags "
        f"(top pair: {top2['tag_a']} vs {top2['tag_b']}, "
        f"sigma_sum={top2['sigma_sum']:.3f})"
    )
    assert math.isclose(top2["sigma_sum"], 2 * BASE_SIGMA, abs_tol=1e-9)
