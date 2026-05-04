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
        "Dyes here means valuable natural textile dye sources, not generic pigments or textile "
        "fibers. Include indigo and woad blue dyes, madder and related red roots, cochineal "
        "or kermes-style insect reds tied to host plants, and tropical dye woods such as "
        "logwood or brazilwood. Do not judge this as cotton, hemp, flax, jute, sisal, wool, "
        "silk, paint minerals, or a generic colored material."
    )
    lines.append(
        "Rank tropical and subtropical indigo farmland or open fields highly; rank tropical "
        "forest, jungle, or woods highly for logwood, brazilwood, and other dye woods. Rank "
        "Mediterranean, continental, and oceanic farmland or grassland well for woad, madder, "
        "and similar temperate dye plants. Arid or semi-arid sparse country can be plausible "
        "for cochineal-like cactus dye or dryland dye plants when soils are not barren and "
        "some moisture or host vegetation is plausible."
    )
    lines.append(
        "Rank down or exclude mentally arctic or cold-arid climates, permafrost, barren, "
        "awful, or very poor soils, mountain wasteland, atolls, severe winter, waterless "
        "arid farmland, grassland, or desert, and arid closed forest, jungle, or woods. "
        "Do not automatically punish forest, woods, jungle, desert, sparse vegetation, "
        "wetlands, mild winter, or normal winter by themselves, because different dye sources "
        "occupy different ecological niches."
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
