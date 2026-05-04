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
        f"support abundant production or natural abundance of the trade good **{tg}** TO EVALUATE is THE BEST FITTING SPECIFIC FRUIT"
        f"This is about the amount of **{tg}** producible or available with 1400-1600 technology. "
        "Using the domain help below and the attributes shown for each option, output a full "
        f"ranking of the line numbers from MOST **{tg}** potential to LEAST. "
        "Use historical and agronomic knowledge only through the domain help; reason from "
        "that help and the option attributes below."
    )
    lines.append("")
    lines.append("Domain help (for interpreting the attributes):")
    lines.append(
        "Fruit is a broad tree-fruit and orchard category for 1400-1600 technology: citrus, "
        "bitter and sweet oranges, apples, pears, stone fruits, dates, figs, pomegranates, "
        "bananas or plantains, and comparable regional tree fruits. Do not judge it like one "
        "single crop. Nearly every warm or temperate region can have some fruit tradition, but "
        "large reliable production depends on a plausible local fruit type and workable orchard "
        "conditions."
    )
    lines.append(
        "Rank Mediterranean and subtropical citrus zones, temperate apple/pear/stone-fruit "
        "zones, humid tropical fruit zones, and irrigated arid oasis fruit zones highly when "
        "the local attributes support them. Fertile well-drained soils, farmland or settled "
        "orchard-like land, woods and forests with wild or managed fruit potential, and jungle "
        "or humid tropical vegetation can all be favorable depending on climate. River or "
        "freshwater lake access matters especially in arid or cold-arid places, where dates, "
        "figs, citrus, pomegranates, and similar fruits need irrigation or oasis water."
    )
    lines.append(
        "Rank down locations with arctic cold, permafrost, barren soil, mountain wasteland, "
        "very poor drainage, cold-arid desert, or severe-winter sparse/desert conditions. Do "
        "not treat arid, tropical, jungle, no-winter, atoll, or wetlands as automatic failures: "
        "dates and oasis fruits can make arid places plausible, tropical tree fruits are central "
        "to the category, and some island or wet humid places can support specialized fruit. "
        "Only treat them as very poor when the shown attributes also indicate bad soil, no "
        "water access where irrigation is needed, or extreme cold."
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
