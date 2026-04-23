from __future__ import annotations

from mod_injector import writer as writer_mod


def test_gen_location_modifiers_contains_keys() -> None:
    loc_to_goods = {"london": [("fish", 0.5)], "paris": [("fish", -0.25), ("wheat", 0.1)]}
    text = writer_mod._gen_location_modifiers(loc_to_goods, decimals=2)
    assert "ppf_loc_london" in text
    assert "local_fish_output_modifier = 0.50" in text
    assert "ppf_loc_paris" in text
    assert "local_wheat_output_modifier = 0.10" in text


def test_gen_on_action_contains_location_blocks() -> None:
    loc_to_goods = {"alpha": [("fish", 0.1)]}
    text = writer_mod._gen_on_action(loc_to_goods)
    assert "location:alpha" in text
    assert "ppf_loc_alpha" in text
