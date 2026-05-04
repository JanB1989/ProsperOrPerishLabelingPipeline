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
        "Tobacco here means cultivated tobacco leaf, mainly Nicotiana tabacum with limited Nicotiana "
        "rustica tolerance: a warm-season annual field crop grown for smoking, chewing, snuff, and "
        "comparable early-modern uses. This is not tea, coffee, cocoa, medicaments, incense, generic "
        "stimulant plants, or herbal smoke plants."
    )
    lines.append(
        "Rank warm tropical, subtropical, Mediterranean, and continental warm-season field zones "
        "highly when they offer enough frost-free days, sun, moderate water, workable well-drained "
        "soil, and a dry ripening or curing window. Favor flatlands, hills, plateaus, farmland, "
        "grasslands, and cleared forest or woodland edges. Tobacco can use modest or light soils "
        "when drainage is good, but it performs poorly on waterlogged, barren, awful, or very poor "
        "soil."
    )
    lines.append(
        "Arid or Mediterranean tobacco is plausible only with river or lake water, irrigation-like "
        "signals, or strong cultivation. Continental normal-winter regions can work because tobacco "
        "is grown as an annual where summers are long and warm enough. Rank down arctic, cold-arid, "
        "oceanic cool-cloudy climates, severe winter, wetlands, atolls, mountain wasteland, dense "
        "jungle, desert or sparse land without water, permafrost, barren, awful, or very poor soils. "
        "Mild or normal winter is not automatically fatal, but severe winter is a strong negative. "
        "Do not use religion, culture, region, ports, or trade-route labels; reason only from the "
        "enabled environmental attributes."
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
