from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from mod_injector.raw_materials import (
    load_raw_material_map,
    sync_raw_materials_from_location_templates,
)


def test_load_raw_material_map_reads_location_templates(tmp_path: Path) -> None:
    path = tmp_path / "location_templates.txt"
    path.write_text(
        """
        rethymno = { topography = hills raw_material = saffron }
        no_raw = { topography = hills }
        candia = {
            topography = plains
            raw_material = goods:cotton
        }
        """,
        encoding="utf-8",
    )

    raw_materials = load_raw_material_map(path)

    assert raw_materials["rethymno"] == "saffron"
    assert raw_materials["candia"] == "cotton"
    assert "no_raw" not in raw_materials


def test_sync_raw_materials_from_location_templates_replaces_stale_values(
    tmp_path: Path,
) -> None:
    path = tmp_path / "location_templates.txt"
    path.write_text(
        """
        rethymno = { raw_material = saffron }
        candia = { raw_material = cotton }
        """,
        encoding="utf-8",
    )
    baseline = pl.DataFrame(
        {
            "location_tag": ["rethymno", "candia", "unknown"],
            "raw_material": ["cotton", "saffron", "fish"],
            "location_size": [19, 20, 21],
        }
    )

    synced = sync_raw_materials_from_location_templates(baseline, path)

    assert synced.select("location_tag", "raw_material", "location_size").to_dicts() == [
        {"location_tag": "rethymno", "raw_material": "saffron", "location_size": 19},
        {"location_tag": "candia", "raw_material": "cotton", "location_size": 20},
        {"location_tag": "unknown", "raw_material": "fish", "location_size": 21},
    ]


def test_load_raw_material_map_errors_when_source_has_no_raw_materials(
    tmp_path: Path,
) -> None:
    path = tmp_path / "location_templates.txt"
    path.write_text("x = { topography = hills }\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no raw_material entries"):
        load_raw_material_map(path)
