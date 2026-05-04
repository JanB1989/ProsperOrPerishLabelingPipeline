"""Per-good ranking prompt (``prompt.py`` beside ``config.yaml``; ``trade_good`` from YAML)."""

from __future__ import annotations

import polars as pl

from feature_generation.config import FeatureGeneratorConfig


def build_user_message(
    *,
    n: int,
    shuffled_tags: list[str],
    df: pl.DataFrame,
    features: FeatureGeneratorConfig,
    trade_good: str,
) -> str:
    """*shuffled_tags[i]* is line option *i+1*; the model returns a permutation of 1..*n* (best first)."""
    tg = (trade_good or "good").strip().lower()
    if len(shuffled_tags) != n:
        raise ValueError("shuffled line count mismatch")
    if "location_tag" not in df.columns:
        raise ValueError("expected location_tag on ranking pool DataFrame")
    by_tag = {str(r["location_tag"]): r for r in df.iter_rows(named=True)}

    lines: list[str] = []
    lines.append(
        "Task: You are estimating which real-world map locations are most likely to "
        f"support abundant production or natural abundance of the trade good **{tg}** "
        f"This is about the amount of **{tg}** producible or available with 1400-1600 technology. "
        "Using the domain help below and the attributes shown for each option, output a full "
        f"ranking of the line numbers from MOST **{tg}** potential to LEAST. "
        "Use historical and agronomic knowledge only through the domain help; reason from "
        "that help and the option attributes below."
    )
    lines.append("")
    lines.append("Domain help (for interpreting the attributes):")
    lines.append(
        "Wild game here means hunted wild animals where meat is the main product, not pelts. "
        "Use deer, wild boar, elk or moose, reindeer or caribou, and North American bison or "
        "buffalo-like plains game as core high-yield examples. Hare, rabbit, ducks, geese, "
        "pheasant, turkey-like birds, and other wild birds are supplementary. African savanna "
        "and woodland game should count when the environment supports substantial hunted meat."
    )
    lines.append(
        "Rank forests, woods, grasslands, savannas, wetlands, river valleys, lake country, "
        "boreal/subarctic ranges, and mixed farmland-edge landscapes highly when they support "
        "large or numerous wild animals. Arctic and severe-winter areas can be good for "
        "reindeer/caribou and other northern game. Tropical and subtropical regions can also "
        "be good, especially African-style grassland, woodland, wetland, or jungle-edge game."
    )
    lines.append(
        "Keep the separation from fur clear: beaver, sable, marten, fox, mink, muskrat, otter, "
        "ermine, and stoat are fur when the pelt is the product; deer, boar, elk, reindeer, "
        "bison, buffalo-like game, rabbits, hares, and wild birds are wild game when meat is "
        "the product. Rank down atolls, mountain wasteland, and dry arid or cold-arid desert "
        "or sparse land without river or lake water because they lack enough water, cover, or "
        "forage for meaningful game populations."
    )
    lines.append("")

    for k in range(1, n + 1):
        tag = shuffled_tags[k - 1]
        row = by_tag.get(tag)
        if row is None:
            raise KeyError(f"location_tag {tag!r} not in ranking pool")
        block: list[str] = [f"— Option {k} —"]
        for src, disp in features.pairs:
            v = row.get(src)
            block.append(f"  {disp}: {v}")
        lines.append("\n".join(block))
        lines.append("")

    lines.append("Respond with a single JSON object only, no other text, in this form:")
    lines.append(
        '{"ranking": [<line numbers from best to worst, e.g. if option 3 is best then 1 next, you write [3,1,...]>] }'
    )
    lines.append(
        "The `ranking` array must be a permutation of the integers 1 through N, "
        "where N is the number of options above."
    )

    return "\n".join(lines)


def system_message() -> str:
    return (
        "You follow instructions and respond with valid minified or pretty-printed JSON only "
        "for the final message when asked; no text before or after the JSON object for that answer."
    )
