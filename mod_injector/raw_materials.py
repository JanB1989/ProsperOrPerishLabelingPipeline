"""Refresh baseline raw-material values from EU5 location templates."""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl


_ENTRY_RE = re.compile(
    r"(?ms)^\s*(?P<tag>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*\{(?P<body>[^{}]*)\}"
)
_RAW_MATERIAL_RE = re.compile(r"\braw_material\s*=\s*(?:goods:)?(?P<good>[A-Za-z_][A-Za-z0-9_]*)")


def load_raw_material_map(location_templates: Path) -> dict[str, str]:
    """Return ``location_tag -> raw_material`` from EU5 ``location_templates.txt``."""
    text = location_templates.read_text(encoding="utf-8-sig")
    out: dict[str, str] = {}
    for match in _ENTRY_RE.finditer(text):
        raw_match = _RAW_MATERIAL_RE.search(match.group("body"))
        if raw_match is not None:
            out[match.group("tag")] = raw_match.group("good")
    if not out:
        raise ValueError(f"{location_templates}: no raw_material entries found")
    return out


def sync_raw_materials_from_location_templates(
    baseline: pl.DataFrame,
    location_templates: Path | None,
) -> pl.DataFrame:
    """Replace baseline ``raw_material`` values with current EU5 template values."""
    if location_templates is None:
        return baseline
    if "location_tag" not in baseline.columns:
        raise ValueError("baseline must contain location_tag to sync raw materials")
    if "raw_material" not in baseline.columns:
        raise ValueError("baseline must contain raw_material to sync raw materials")

    raw_by_location = load_raw_material_map(location_templates)
    replacements = pl.DataFrame(
        {
            "location_tag": list(raw_by_location.keys()),
            "__current_raw_material": list(raw_by_location.values()),
        }
    )
    return (
        baseline.join(replacements, on="location_tag", how="left")
        .with_columns(
            pl.coalesce("__current_raw_material", "raw_material").alias("raw_material")
        )
        .drop("__current_raw_material")
    )
