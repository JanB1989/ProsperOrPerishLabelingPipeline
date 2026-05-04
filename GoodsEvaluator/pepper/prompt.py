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
        "Pepper here means pungent non-Capsicum pepper spices: primarily black pepper "
        "(Piper nigrum), with long pepper, cubeb, Sichuan pepper, grains of paradise or "
        "melegueta pepper, and close Old World pepper-like analogues. This is not chili "
        "or New World Capsicum, and it is not generic spices or medicaments."
    )
    lines.append(
        "Rank humid tropical and subtropical jungle, forest, woods, shaded farmland or agroforestry, "
        "hills, flatlands, lower mountains, and plateaus highest when soils are fertile and "
        "well-drained. True black pepper is a warm humid climbing vine needing shade or support, "
        "moisture, and no frost. Long pepper, cubeb, and grains of paradise fit warm humid "
        "tropical settings; Sichuan-pepper-like shrubs can make some continental woods, forest, "
        "or farmland plausible but should rank below true humid tropical pepper zones."
    )
    lines.append(
        "Rank down or exclude mentally arctic, cold-arid, arid, oceanic, Mediterranean, atolls, "
        "wetlands, mountain wasteland, desert, sparse land, permafrost, barren, awful, or very "
        "poor soils, and mild or severe winter. Normal winter is only tolerable for hardy "
        "Sichuan-pepper-like cases, not for true black pepper. Do not use religion, culture, "
        "region, or trade-route labels; reason only from the enabled environmental attributes."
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
