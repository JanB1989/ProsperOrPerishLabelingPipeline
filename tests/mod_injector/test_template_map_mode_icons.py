from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "mod_templates" / "prosper_or_perish_farming"


def test_template_has_icons_for_each_local_output_map_mode() -> None:
    map_modes = TEMPLATE / "in_game" / "gfx" / "map" / "map_modes" / "pp_local_output_modifier_map_modes.txt"
    text = map_modes.read_text(encoding="utf-8-sig")
    mode_ids = sorted(set(re.findall(r"(?m)^(pp_local_[a-z0-9_]+_output_modifier)\s*=\s*\{", text)))

    assert mode_ids
    for base in ("in_game", "main_menu"):
        icon_dir = TEMPLATE / base / "gfx" / "interface" / "icons" / "map_modes"
        missing = [mode_id for mode_id in mode_ids if not (icon_dir / f"{mode_id}.dds").is_file()]
        assert missing == []
