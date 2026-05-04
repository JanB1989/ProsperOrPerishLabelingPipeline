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
        "Millet here means a broad sturdy-grain category: pearl millet, finger millet, proso "
        "or foxtail millets, and sorghum-like hardy dryland cereals. Judge it as warm-season, "
        "heat-tolerant, drought-tolerant, low-input grain for 1400-1600 technology, not as "
        "cool-season wheat. These grains are especially important in semi-arid Africa and "
        "Asia, dry tropical or subtropical zones, and marginal warm lands where wheat is less "
        "reliable."
    )
    lines.append(
        "Rank warm grasslands, farmland, sparse Sahel-like country, plateaus, flatlands, and "
        "hills highest when there is enough seasonal moisture or simple water access. Arid, "
        "subtropical, and tropical dryland settings can be strong if they are not true desert "
        "and not waterlogged. Poor or very poor soil is less damaging here than for wheat, "
        "because millet and sorghum tolerate low fertility better, but barren soil still fails."
    )
    lines.append(
        "Rank down arctic and cold-arid climates, severe winters, permafrost, wetlands, dense "
        "humid jungle, atolls, mountain wasteland, and true desert. No winter is not a problem: "
        "these are warm-season grains. They differ from wheat by liking heat and tolerating "
        "drought, but they still need a warm frost-free growing season, drainage, and at least "
        "some seasonal moisture."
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
