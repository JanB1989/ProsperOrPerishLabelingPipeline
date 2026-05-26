"""Load ``mod_injector_config.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class GoodSpec:
    trade_good: str
    evaluator_config: Path
    enabled: bool
    scale: str | None
    scale_args: dict[str, Any]


@dataclass(frozen=True)
class ModInjectorConfig:
    config_path: Path
    mod_name: str
    mod_output_dir: Path
    template_dir: Path
    baseline_parquet: Path | None
    raw_material_location_templates: Path | None
    defaults: dict[str, Any]
    modifier_prefix: str
    generated_label: str
    preserve_metadata: bool
    managed_write_mode: str
    population_capacity_config_path: Path | None
    goods: tuple[GoodSpec, ...]


def _resolve(path: str | Path, base: Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def _wsl_path_from_windows(value: str) -> Path | None:
    if len(value) < 3 or value[1] != ":" or value[2] not in {"\\", "/"}:
        return None
    drive = value[0].lower()
    rest = value[3:].replace("\\", "/")
    return Path("/mnt") / drive / rest


def _resolve_existing_path(path: str | Path, base: Path) -> Path:
    raw = str(path)
    resolved = _resolve(raw, base)
    if resolved.exists():
        return resolved
    wsl = _wsl_path_from_windows(raw)
    if wsl is not None and wsl.exists():
        return wsl.resolve()
    return resolved


def _raw_material_location_templates(base: Path, raw: dict[str, Any]) -> Path | None:
    direct = raw.get("raw_material_location_templates") or raw.get("rawMaterialLocationTemplates")
    if direct and str(direct).strip():
        return _resolve_existing_path(str(direct).strip(), base)

    load_order = raw.get("raw_material_load_order") or raw.get("rawMaterialLoadOrder")
    if not load_order or not str(load_order).strip():
        return None

    import tomllib

    load_order_path = _resolve_existing_path(str(load_order).strip(), base)
    data = tomllib.loads(load_order_path.read_text(encoding="utf-8"))
    paths = data.get("paths") if isinstance(data, dict) else None
    if not isinstance(paths, dict):
        raise ValueError(f"{load_order_path}: missing [paths] table")
    vanilla_root = paths.get("vanilla_root")
    if not vanilla_root or not str(vanilla_root).strip():
        raise ValueError(f"{load_order_path}: missing paths.vanilla_root")
    vanilla_path = _resolve_existing_path(str(vanilla_root).strip(), load_order_path.parent)
    return vanilla_path / "game" / "in_game" / "map_data" / "location_templates.txt"


def _goods_evaluator_root(base: Path, raw: dict[str, Any]) -> Path:
    key = raw.get("goods_evaluator_root") or raw.get("goodsEvaluatorRoot")
    rel = str(key).strip() if key is not None and str(key).strip() else "GoodsEvaluator"
    return _resolve(rel, base)


def _discover_good_specs(cfg_path: Path, base: Path, raw: dict[str, Any]) -> list[GoodSpec]:
    """One :class:`GoodSpec` per subfolder of ``GoodsEvaluator/`` that contains ``config.yaml``."""
    gev = _goods_evaluator_root(base, raw)
    if not gev.is_dir():
        raise FileNotFoundError(
            f"{cfg_path}: auto-discover goods expected directory {gev} (set goods_evaluator_root to override)"
        )
    dirs = sorted(
        (d for d in gev.iterdir() if d.is_dir() and (d / "config.yaml").is_file()),
        key=lambda p: p.name.lower(),
    )
    if not dirs:
        raise ValueError(
            f"{cfg_path}: auto-discover found no evaluators (no */config.yaml under {gev}). "
            "Add a good under GoodsEvaluator/<name>/config.yaml or set an explicit goods: list."
        )
    goods: list[GoodSpec] = []
    seen_trade: set[str] = set()
    for d in dirs:
        ypath = d / "config.yaml"
        yraw = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        if not isinstance(yraw, dict):
            raise ValueError(f"{ypath}: top level must be a mapping")
        tg = str(yraw.get("trade_good", "") or "").strip().lower()
        if not tg:
            tg = d.name.strip().lower()
        if not tg:
            raise ValueError(f"{cfg_path}: could not derive trade_good for {ypath}")
        if tg in seen_trade:
            raise ValueError(
                f"{cfg_path}: auto-discover duplicate trade_good {tg!r} "
                f"(from {ypath} and another folder under {gev})"
            )
        seen_trade.add(tg)
        goods.append(
            GoodSpec(
                trade_good=tg,
                evaluator_config=ypath.resolve(),
                enabled=True,
                scale=None,
                scale_args={},
            )
        )
    return goods


def load_mod_injector_config(path: Path | str) -> ModInjectorConfig:
    cfg_path = Path(path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{cfg_path}: top level must be a mapping")
    base = cfg_path.parent
    mod_name = str(raw.get("mod_name", "Prosper or Perish Farming")).strip() or "Prosper or Perish Farming"
    mod_out = _resolve(str(raw.get("mod_output_dir", "")), base)
    tmpl = _resolve(str(raw.get("template_dir", "mod_templates/prosper_or_perish_farming")), base)
    bq = raw.get("baseline_parquet") or raw.get("baselineParquet")
    baseline = _resolve(str(bq), base) if bq and str(bq).strip() else None
    raw_material_location_templates = _raw_material_location_templates(base, raw)
    defaults = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
    modifier_prefix = str(raw.get("modifier_prefix", raw.get("modifierPrefix", "ppf"))).strip() or "ppf"
    generated_label = (
        str(raw.get("generated_label", raw.get("generatedLabel", "Prosper or Perish Farming"))).strip()
        or "Prosper or Perish Farming"
    )
    preserve_metadata_raw = raw.get("preserve_metadata", raw.get("preserveMetadata", False))
    preserve_metadata = (
        preserve_metadata_raw.strip().lower() in {"1", "true", "yes", "on"}
        if isinstance(preserve_metadata_raw, str)
        else bool(preserve_metadata_raw)
    )
    managed_write_mode = str(
        raw.get("managed_write_mode", raw.get("managedWriteMode", "template_copy"))
    ).strip() or "template_copy"
    if managed_write_mode not in {"template_copy", "mod_root"}:
        raise ValueError(
            f"{cfg_path}: managed_write_mode must be 'template_copy' or 'mod_root'"
        )
    population_capacity_config = raw.get("population_capacity_config") or raw.get("populationCapacityConfig")
    population_capacity_config_path = (
        _resolve(str(population_capacity_config), base)
        if population_capacity_config and str(population_capacity_config).strip()
        else None
    )
    goods_raw = raw.get("goods")
    goods: list[GoodSpec]
    if goods_raw is None or goods_raw == []:
        goods = _discover_good_specs(cfg_path, base, raw)
    elif isinstance(goods_raw, list):
        goods = []
        for i, item in enumerate(goods_raw):
            if not isinstance(item, dict):
                raise ValueError(f"{cfg_path}: goods[{i}] must be a mapping")
            tg = str(item.get("trade_good", item.get("tradeGood", ""))).strip()
            if not tg:
                raise ValueError(f"{cfg_path}: goods[{i}].trade_good is required")
            ev = item.get("evaluator_config") or item.get("evaluatorConfig")
            if not ev or not str(ev).strip():
                raise ValueError(f"{cfg_path}: goods[{i}].evaluator_config is required")
            evp = _resolve(str(ev).strip(), base)
            en = item.get("enabled", True)
            enabled = bool(en) if not isinstance(en, str) else en.strip().lower() in {"1", "true", "yes", "on"}
            sc = item.get("scale")
            scale = str(sc).strip() if sc is not None and str(sc).strip() else None
            sa = item.get("scale_args") or item.get("scaleArgs")
            scale_args = dict(sa) if isinstance(sa, dict) else {}
            goods.append(
                GoodSpec(
                    trade_good=tg,
                    evaluator_config=evp,
                    enabled=enabled,
                    scale=scale,
                    scale_args=scale_args,
                )
            )
        if not goods:
            raise ValueError(f"{cfg_path}: goods list is empty; omit goods to auto-discover from GoodsEvaluator/")
    else:
        raise ValueError(f"{cfg_path}: goods must be a list, empty list for auto-discover, or omitted")
    return ModInjectorConfig(
        config_path=cfg_path,
        mod_name=mod_name,
        mod_output_dir=mod_out,
        template_dir=tmpl,
        baseline_parquet=baseline,
        raw_material_location_templates=raw_material_location_templates,
        defaults=dict(defaults),
        modifier_prefix=modifier_prefix,
        generated_label=generated_label,
        preserve_metadata=preserve_metadata,
        managed_write_mode=managed_write_mode,
        population_capacity_config_path=population_capacity_config_path,
        goods=tuple(goods),
    )
