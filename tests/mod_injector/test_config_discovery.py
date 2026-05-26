"""Auto-discovery of goods from ``GoodsEvaluator/*/config.yaml``."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from mod_injector.config import load_mod_injector_config


def test_load_mod_injector_config_discovers_when_goods_omitted(tmp_path: Path) -> None:
    (tmp_path / "GoodsEvaluator" / "alpha").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "beta").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "alpha" / "config.yaml").write_text(
        "trade_good: alpha\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    (tmp_path / "GoodsEvaluator" / "beta" / "config.yaml").write_text(
        "trade_good: beta\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mod_injector_config.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: Test
            mod_output_dir: out
            template_dir: tpl
            baseline_parquet: base.parquet
            defaults: {}
            """
        ).strip(),
        encoding="utf-8",
    )
    cfg = load_mod_injector_config(cfg_path)
    assert [g.trade_good for g in cfg.goods] == ["alpha", "beta"]
    assert all(g.enabled for g in cfg.goods)
    assert cfg.goods[0].evaluator_config == (tmp_path / "GoodsEvaluator" / "alpha" / "config.yaml").resolve()


def test_load_mod_injector_config_discovers_trade_good_from_folder_name(tmp_path: Path) -> None:
    (tmp_path / "GoodsEvaluator" / "rice").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "rice" / "config.yaml").write_text(
        "baseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        "mod_name: T\nmod_output_dir: o\ntemplate_dir: t\nbaseline_parquet: b.parquet\ndefaults: {}\n",
        encoding="utf-8",
    )
    cfg = load_mod_injector_config(cfg_path)
    assert len(cfg.goods) == 1
    assert cfg.goods[0].trade_good == "rice"


def test_load_mod_injector_config_discovers_duplicate_trade_good_errors(tmp_path: Path) -> None:
    (tmp_path / "GoodsEvaluator" / "a").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "b").mkdir(parents=True)
    for sub in ("a", "b"):
        (tmp_path / "GoodsEvaluator" / sub / "config.yaml").write_text(
            "trade_good: same\nbaseline_parquet: ../base.parquet\n",
            encoding="utf-8",
        )
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        "mod_name: T\nmod_output_dir: o\ntemplate_dir: t\nbaseline_parquet: b.parquet\ndefaults: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate trade_good"):
        load_mod_injector_config(cfg_path)


def test_load_mod_injector_config_explicit_goods_still_works(tmp_path: Path) -> None:
    (tmp_path / "GoodsEvaluator" / "ignored").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "ignored" / "config.yaml").write_text(
        "trade_good: ignored\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    (tmp_path / "custom").mkdir(parents=True)
    y = tmp_path / "custom" / "only.yaml"
    y.write_text("trade_good: only\nbaseline_parquet: ../base.parquet\n", encoding="utf-8")

    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: T
            mod_output_dir: o
            template_dir: t
            baseline_parquet: b.parquet
            defaults: {}
            goods:
              - trade_good: only
                evaluator_config: custom/only.yaml
            """
        ).strip(),
        encoding="utf-8",
    )
    cfg = load_mod_injector_config(cfg_path)
    assert len(cfg.goods) == 1
    assert cfg.goods[0].trade_good == "only"


def test_load_mod_injector_config_accepts_population_capacity_config(tmp_path: Path) -> None:
    (tmp_path / "GoodsEvaluator" / "rice").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "rice" / "config.yaml").write_text(
        "trade_good: rice\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    (tmp_path / "population_capacity.toml").write_text("[capacity_scale]\nmin = 0\nmax = 160\n", encoding="utf-8")
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: T
            mod_output_dir: o
            template_dir: t
            baseline_parquet: b.parquet
            population_capacity_config: population_capacity.toml
            defaults: {}
            """
        ).strip(),
        encoding="utf-8",
    )

    cfg = load_mod_injector_config(cfg_path)

    assert cfg.population_capacity_config_path == tmp_path / "population_capacity.toml"


def test_load_mod_injector_config_accepts_raw_material_location_templates(
    tmp_path: Path,
) -> None:
    (tmp_path / "GoodsEvaluator" / "rice").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "rice" / "config.yaml").write_text(
        "trade_good: rice\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    (tmp_path / "location_templates.txt").write_text(
        "x = { raw_material = rice }\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: T
            mod_output_dir: o
            template_dir: t
            baseline_parquet: b.parquet
            raw_material_location_templates: location_templates.txt
            defaults: {}
            """
        ).strip(),
        encoding="utf-8",
    )

    cfg = load_mod_injector_config(cfg_path)

    assert cfg.raw_material_location_templates == tmp_path / "location_templates.txt"


def test_load_mod_injector_config_derives_raw_material_templates_from_load_order(
    tmp_path: Path,
) -> None:
    (tmp_path / "GoodsEvaluator" / "rice").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "rice" / "config.yaml").write_text(
        "trade_good: rice\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    vanilla = tmp_path / "vanilla"
    (vanilla / "game" / "in_game" / "map_data").mkdir(parents=True)
    load_order = tmp_path / "constructor.load_order.toml"
    load_order.write_text(f'[paths]\nvanilla_root = "{vanilla.as_posix()}"\n', encoding="utf-8")
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: T
            mod_output_dir: o
            template_dir: t
            baseline_parquet: b.parquet
            raw_material_load_order: constructor.load_order.toml
            defaults: {}
            """
        ).strip(),
        encoding="utf-8",
    )

    cfg = load_mod_injector_config(cfg_path)

    assert (
        cfg.raw_material_location_templates
        == vanilla / "game" / "in_game" / "map_data" / "location_templates.txt"
    )


def test_load_mod_injector_config_goods_evaluator_root_override(tmp_path: Path) -> None:
    (tmp_path / "evals" / "zeta").mkdir(parents=True)
    (tmp_path / "evals" / "zeta" / "config.yaml").write_text(
        "trade_good: zeta\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: T
            mod_output_dir: o
            template_dir: t
            baseline_parquet: b.parquet
            defaults: {}
            goods_evaluator_root: evals
            """
        ).strip(),
        encoding="utf-8",
    )
    cfg = load_mod_injector_config(cfg_path)
    assert len(cfg.goods) == 1
    assert cfg.goods[0].trade_good == "zeta"


def test_load_mod_injector_config_preserve_metadata_flag(tmp_path: Path) -> None:
    (tmp_path / "GoodsEvaluator" / "alpha").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "alpha" / "config.yaml").write_text(
        "trade_good: alpha\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: T
            mod_output_dir: o
            template_dir: t
            baseline_parquet: b.parquet
            defaults: {}
            preserve_metadata: true
            """
        ).strip(),
        encoding="utf-8",
    )
    cfg = load_mod_injector_config(cfg_path)
    assert cfg.preserve_metadata is True


def test_load_mod_injector_config_discover_empty_goods_evaluator_errors(tmp_path: Path) -> None:
    """``goods: []`` triggers discovery; an empty tree must error clearly."""
    cfg_path = tmp_path / "mod.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            mod_name: T
            mod_output_dir: o
            template_dir: t
            baseline_parquet: b.parquet
            defaults: {}
            goods: []
            """
        ).strip(),
        encoding="utf-8",
    )
    (tmp_path / "GoodsEvaluator").mkdir()
    with pytest.raises(ValueError, match="no evaluators"):
        load_mod_injector_config(cfg_path)


def test_load_mod_injector_config_null_goods_discovers(tmp_path: Path) -> None:
    (tmp_path / "GoodsEvaluator" / "gamma").mkdir(parents=True)
    (tmp_path / "GoodsEvaluator" / "gamma" / "config.yaml").write_text(
        "trade_good: gamma\nbaseline_parquet: ../base.parquet\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mod.yaml"
    raw = {
        "mod_name": "T",
        "mod_output_dir": "o",
        "template_dir": "t",
        "baseline_parquet": "b.parquet",
        "defaults": {},
        "goods": None,
    }
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_mod_injector_config(cfg_path)
    assert [g.trade_good for g in cfg.goods] == ["gamma"]
