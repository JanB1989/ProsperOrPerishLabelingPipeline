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
    defaults: dict[str, Any]
    goods: tuple[GoodSpec, ...]


def _resolve(path: str | Path, base: Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (base / p).resolve()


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
    defaults = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
    goods_raw = raw.get("goods")
    if not isinstance(goods_raw, list) or not goods_raw:
        raise ValueError(f"{cfg_path}: goods must be a non-empty list")
    goods: list[GoodSpec] = []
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
    return ModInjectorConfig(
        config_path=cfg_path,
        mod_name=mod_name,
        mod_output_dir=mod_out,
        template_dir=tmpl,
        baseline_parquet=baseline,
        defaults=dict(defaults),
        goods=tuple(goods),
    )
