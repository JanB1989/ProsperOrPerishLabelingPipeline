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
        "Livestock here means domesticated food-producing animals raised by humans with "
        "1400-1600 technology: cattle, goats, pigs, chickens or other poultry, and water "
        "buffalo. Exclude sheep, horses, and elephants from the concept. Do not judge this "
        "as one species: goats tolerate dry rough country better than cattle, pigs and "
        "chickens can use settlement scraps and forest mast, cattle and buffalo need more "
        "water and feed, and water buffalo fit warm wet lowlands especially well."
    )
    lines.append(
        "Rank grasslands, farmland, open woods, and mixed forest/settlement landscapes highly "
        "when climate and water access make year-round husbandry plausible. Rivers and "
        "freshwater lakes matter strongly in arid and cold-arid places because animals need "
        "watering points and feed production. Tropical and subtropical wetlands can be good "
        "for water buffalo, pigs, poultry, and cattle if warmth and vegetation are present; "
        "temperate and Mediterranean grasslands or farm districts are strong for cattle, "
        "goats, pigs, and poultry."
    )
    lines.append(
        "Rank down places with arctic cold, mountain wasteland, atolls, cold-arid wetlands, "
        "and dry desert or sparse land without river or lake water. Winter is manageable in "
        "settled farming and grazing regions if stored fodder or sheltered husbandry is "
        "plausible, but severe winter combined with desert or sparse vegetation and no mapped "
        "water should be treated as very poor. Do not treat jungle, wetlands, tropical climate, "
        "or no winter as automatic failures, because pigs, poultry, cattle, goats, and water "
        "buffalo cover different ecological niches."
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
