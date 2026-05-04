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
        "Horses here means domesticated horse production and abundance with 1400-1600 "
        "technology: breeding stock, cavalry or remount horses, pack and draft horses, and "
        "pastoral horse herds. Judge horse ecology specifically, not a broad animal category. "
        "Horses need open forage, pasture or hay, dependable clean water, and firm enough "
        "ground for hooves and movement."
    )
    lines.append(
        "Rank open grasslands, steppe, farmland, plateaus, flatlands, and gentle hills highest "
        "when they have pasture or hay potential and water access. Continental, Mediterranean, "
        "oceanic, subtropical, and cold steppe-like regions can all be strong if vegetation is "
        "open and forage is reliable. Horses tolerate dry cold better than heat and humidity "
        "when they have forage, water, and some shelter, so severe winter is not automatically "
        "bad in good open horse country."
    )
    lines.append(
        "Rank down dense forest, jungle, wetlands, atolls, mountain wasteland, arctic climate, "
        "permafrost, barren or awful soil, desert vegetation, and waterless arid or cold-arid "
        "land. Humid tropical forest or jungle should rank very low because heat, humidity, "
        "disease pressure, and lack of open pasture work against horse production. Do not "
        "exclude tropical or subtropical grassland and farmland by climate alone, and do not "
        "exclude mountains unless they are mountain wasteland."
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
