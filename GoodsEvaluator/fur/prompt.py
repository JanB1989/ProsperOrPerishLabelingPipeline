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
        "Fur here means trapped wild furbearers whose pelts are the main product, not meat. "
        "Use the early-modern fur-trade backbone: beaver, sable, marten, and fox first; mink, "
        "muskrat, otter, ermine, and stoat as supporting species. Do not rank deer or other "
        "large hunted meat animals as fur just because they have hides; those belong to wild "
        "game when meat is the economic intent."
    )
    lines.append(
        "Rank cold and cool forest, woods, wetlands, river valleys, lake country, boreal or "
        "northern continental zones, and arctic/subarctic fox or ermine country highly. River "
        "or freshwater lake access matters because beaver, otter, mink, and muskrat are tied "
        "to water, while sable and marten favor forested northern landscapes. Severe winter is "
        "often positive for fur quality and pelt value."
    )
    lines.append(
        "Rank down tropical, arid, no-winter open, Mediterranean open, and subtropical open "
        "land because they do not represent the cold pelt economy that drove fur trade systems. "
        "Atolls, mountain wasteland, desert without water, and farmland without water are also "
        "poor. Wetlands are usually good for fur when not hot/arid because they support beaver, "
        "mink, muskrat, and otter."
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
