from __future__ import annotations

import os
from pathlib import Path

from mod_injector import writer as writer_mod


def test_gen_location_modifiers_contains_keys() -> None:
    loc_to_goods = {"london": [("fish", 0.5)], "paris": [("fish", -0.25), ("wheat", 0.1)]}
    text = writer_mod._gen_location_modifiers(loc_to_goods, decimals=2)
    assert "ppf_loc_london" in text
    assert "local_fish_output_modifier = 0.50" in text
    assert "ppf_loc_paris" in text
    assert "local_wheat_output_modifier = 0.10" in text


def test_gen_location_modifiers_contains_extra_population_capacity() -> None:
    loc_to_goods = {"rice_delta": [("rice", 0.4)]}
    text = writer_mod._gen_location_modifiers(
        loc_to_goods,
        extra_location_modifiers={"rice_delta": {"local_population_capacity": 115}},
        decimals=2,
    )

    assert text.count("local_population_capacity =") == 1
    assert "local_population_capacity = 115" in text
    assert "local_rice_output_modifier = 0.40" in text


def test_gen_on_action_includes_capacity_only_locations() -> None:
    text = writer_mod._gen_on_action(
        {},
        extra_location_modifiers={"rice_delta": {"local_population_capacity": 115}},
    )

    assert "location:rice_delta" in text
    assert "ppf_loc_rice_delta" in text


def test_gen_on_action_contains_location_blocks() -> None:
    loc_to_goods = {"alpha": [("fish", 0.1)]}
    text = writer_mod._gen_on_action(loc_to_goods)
    assert "location:alpha" in text
    assert "ppf_loc_alpha" in text


def test_write_mod_can_preserve_existing_metadata(tmp_path: Path) -> None:
    template = tmp_path / "template"
    (template / ".metadata").mkdir(parents=True)
    (template / ".metadata" / "metadata.json").write_text('{"name":"Template"}', encoding="utf-8")
    (template / ".metadata" / "thumbnail.png").write_bytes(b"template-png")
    loc = template / "main_menu" / "localization" / "english"
    loc.mkdir(parents=True)
    (loc / "pp_local_output_modifier_map_modes_l_english.yml").write_text("l_english:\n", encoding="utf-8")

    mod_path = tmp_path / "out" / "Foundations"
    (mod_path / ".metadata").mkdir(parents=True)
    (mod_path / ".metadata" / "metadata.json").write_text('{"name":"Foundations"}', encoding="utf-8")
    (mod_path / ".metadata" / "thumbnail.png").write_bytes(b"foundations-png")

    writer_mod.write_mod(
        tmp_path / "out",
        template,
        "Foundations",
        {"alpha": [("fish", 0.1)]},
        preserve_metadata=True,
    )

    assert (mod_path / ".metadata" / "metadata.json").read_text(encoding="utf-8") == '{"name":"Foundations"}'
    assert (mod_path / ".metadata" / "thumbnail.png").read_bytes() == b"foundations-png"


def test_write_managed_mod_only_writes_generated_files(tmp_path: Path) -> None:
    mod_path = tmp_path / "Prosper"
    metadata = mod_path / ".metadata" / "metadata.json"
    unmanaged = mod_path / "in_game" / "common" / "buildings" / "handmade.txt"
    metadata.parent.mkdir(parents=True)
    unmanaged.parent.mkdir(parents=True)
    metadata.write_text('{"name":"Prosper"}', encoding="utf-8")
    unmanaged.write_text("handmade = {}\n", encoding="utf-8")

    writer_mod.write_managed_mod(
        mod_path,
        {"alpha": [("fish", 0.1)]},
        modifier_prefix="pp",
        generated_label="Prosper or Perish",
    )

    assert metadata.read_text(encoding="utf-8") == '{"name":"Prosper"}'
    assert unmanaged.read_text(encoding="utf-8") == "handmade = {}\n"
    assert (mod_path / "main_menu" / "common" / "static_modifiers" / "pp_location_modifiers.txt").is_file()
    assert (mod_path / "in_game" / "common" / "on_action" / "pp_apply_location_modifiers.txt").is_file()
    assert (
        mod_path / "main_menu" / "localization" / "english" / "pp_location_modifiers_l_english.yml"
    ).is_file()
    assert not (mod_path / "in_game" / "gfx" / "map" / "map_modes" / "pp_local_output_modifier_map_modes.txt").exists()


def test_write_managed_mod_preserves_unchanged_generated_mtime(tmp_path: Path) -> None:
    mod_path = tmp_path / "Prosper"
    mod_path.mkdir()

    writer_mod.write_managed_mod(
        mod_path,
        {"alpha": [("fish", 0.1)]},
        modifier_prefix="pp",
        generated_label="Prosper or Perish",
    )
    generated = mod_path / "main_menu" / "common" / "static_modifiers" / "pp_location_modifiers.txt"
    fixed_time = 1_700_000_000_000_000_000
    os.utime(generated, ns=(fixed_time, fixed_time))

    writer_mod.write_managed_mod(
        mod_path,
        {"alpha": [("fish", 0.1)]},
        modifier_prefix="pp",
        generated_label="Prosper or Perish",
    )

    assert generated.stat().st_mtime_ns == fixed_time
