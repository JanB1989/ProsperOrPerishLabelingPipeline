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
        "Legumes here means edible pulse and bean crops: peas, lentils, chickpeas, fava beans, "
        "cowpeas, common beans, pigeon peas, soybeans, and similar dry or fresh food legumes. "
        "This is not a cereal staple category: do not judge it as wheat, maize, rice, or "
        "sturdy grains. Rank nitrogen-fixing pulse crops grown in fields, gardens, rotations, "
        "and dryland smallholder systems."
    )
    lines.append(
        "Rank farmland, grasslands, sparse dryland fields, and open hills or plateaus highest "
        "where soils are workable and enough seasonal water exists. Cool-season peas, lentils, "
        "fava beans, chickpeas, and vetch-like pulses fit temperate, Mediterranean, oceanic, "
        "and continental zones. Cowpeas, pigeon peas, common beans, soybeans, and related "
        "warm-season legumes fit tropical and subtropical zones. Drought-tolerant pulses can "
        "work in arid or cold-arid regions when river or lake water, seasonal rainfall, or "
        "dryland farming conditions are plausible."
    )
    lines.append(
        "Rank down or exclude mentally wetlands, atolls, mountain wasteland, arctic climate, "
        "permafrost, barren or awful soils, closed forest, jungle, woods, desert, and waterless "
        "arid or cold-arid open land. Soil poor or very poor is not automatically fatal because "
        "many legumes tolerate lower fertility, but very poor sparse land without water is "
        "too marginal. Winter is not automatically fatal because many legumes are annual "
        "cool-season or summer crops; severe winter mainly breaks marginal dry open locations."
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
