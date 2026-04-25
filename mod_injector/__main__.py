"""CLI: broadcast MMR, scale, validate, write Prosper or Perish Farming mod."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

import polars as pl

from feature_generation.baseline_parquet import DEALBREAKER_COLUMN
from feature_generation.config import load_feature_generator_config
from mod_injector.broadcast import (
    apply_dealbreaker_productivity,
    broadcast_to_locations,
    compute_mmr_table,
)
from mod_injector.cli_feedback import banner, bullet, done_summary, kv, phase, subbanner
from mod_injector.config import ModInjectorConfig, load_mod_injector_config
from mod_injector.scaling import ScaleMode, apply_scale
from mod_injector.validation import check_hash_broadcast_consistency, check_raw_material_coverage
from mod_injector.writer import build_location_to_goods, write_mod


def _default_config_path() -> Path:
    here = Path(__file__).resolve().parents[1]
    return here / "mod_injector_config.yaml"


def _scale_for_good(cfg: ModInjectorConfig, g, cli_scale: str | None) -> tuple[ScaleMode, dict]:
    d = cfg.defaults
    mode = cli_scale or g.scale or str(d.get("scale", "rank_uniform"))
    args: dict = {}
    if isinstance(d.get("scale_args"), dict):
        args.update(d["scale_args"])
    args.update(g.scale_args)
    if mode not in ("rank_uniform", "min_max_linear", "linear_percentile", "tanh_iqr"):
        raise ValueError(f"unknown scale mode: {mode!r}")
    return cast(ScaleMode, mode), args


def run(cfg: ModInjectorConfig, *, goods_filter: set[str] | None, cli_scale: str | None, dry_run: bool) -> int:
    frames: list[pl.DataFrame] = []
    baseline_path = cfg.baseline_parquet
    if baseline_path is None or not baseline_path.is_file():
        raise FileNotFoundError(
            f"baseline_parquet missing or not found: {baseline_path}. Set baseline_parquet in {cfg.config_path}"
        )
    baseline = pl.read_parquet(baseline_path)
    phase(1, 3, "Broadcast + validate per good")
    for g in cfg.goods:
        if not g.enabled:
            continue
        if goods_filter is not None and g.trade_good not in goods_filter:
            continue
        if not g.evaluator_config.is_file():
            raise FileNotFoundError(f"evaluator config not found: {g.evaluator_config}")
        mode, scale_args = _scale_for_good(cfg, g, cli_scale)
        mmr_mean_center = bool(cfg.defaults.get("mmr_mean_center", True))
        fgc = load_feature_generator_config(g.evaluator_config)
        mmr_t = compute_mmr_table(g.evaluator_config, baseline=baseline)
        broad = broadcast_to_locations(baseline, g.evaluator_config, mmr_t)
        check_hash_broadcast_consistency(broad)
        scaled = apply_scale(
            broad,
            mode=mode,
            mmr_col="mmr",
            out_col="productivity",
            mmr_mean_center=mmr_mean_center,
            **scale_args,
        )
        scaled = apply_dealbreaker_productivity(scaled, fgc)
        sc = scaled.with_columns(pl.lit(g.trade_good).alias("good"))
        keep = [
            c
            for c in (
                "location_tag",
                "good",
                "productivity",
                "raw_material",
                "super_region",
                "feature_hash",
                "mmr",
                DEALBREAKER_COLUMN,
            )
            if c in sc.columns
        ]
        sc = sc.select(keep)
        check_raw_material_coverage(
            sc,
            baseline,
            g.trade_good,
            strict=True,
            dealbreaker_col=DEALBREAKER_COLUMN,
        )
        frames.append(sc)
    if not frames:
        print("ERROR: no goods selected or all disabled.", file=sys.stderr)
        return 1
    merged = pl.concat(frames, how="diagonal")
    phase(2, 3, "Build location modifier map")
    rd = int(cfg.defaults.get("round_decimals", 2))
    dz = bool(cfg.defaults.get("drop_zero_productivity", cfg.defaults.get("drop_zero_rows", True)))
    loc_to_goods = build_location_to_goods(merged, round_decimals=rd, drop_zero=dz)
    if not loc_to_goods:
        print("ERROR: no location modifiers after rounding / drop zero.", file=sys.stderr)
        return 1
    if dry_run:
        subbanner("Dry run (no mod write)")
        kv(
            [
                ("Distinct locations", f"{len(loc_to_goods):,}"),
                ("Total keys", f"{sum(len(v) for v in loc_to_goods.values()):,}"),
                ("Goods", ", ".join(sorted({g for v in loc_to_goods.values() for g, _ in v}))),
            ]
        )
        return 0
    phase(3, 3, "Write mod")
    mod_path = write_mod(
        cfg.mod_output_dir,
        cfg.template_dir,
        cfg.mod_name,
        loc_to_goods,
        round_decimals=rd,
    )
    done_summary(
        [
            ("Mod", cfg.mod_name),
            ("Path", str(mod_path)),
            ("Locations", f"{len(loc_to_goods):,}"),
        ]
    )
    subbanner("In EU5")
    bullet(f"Enable mod: {cfg.mod_name!r}")
    for gn in sorted({g for v in loc_to_goods.values() for g, _ in v}):
        bullet(f"Map mode: pp_local_{gn}_output_modifier")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to mod_injector_config.yaml (default: <repo>/mod_injector_config.yaml)",
    )
    p.add_argument(
        "--goods",
        type=str,
        default=None,
        help="Comma-separated trade_good names to inject (default: all enabled in YAML).",
    )
    p.add_argument(
        "--scale",
        type=str,
        default=None,
        choices=["rank_uniform", "min_max_linear", "linear_percentile", "tanh_iqr"],
        help="Override scale mode for all selected goods (else YAML per-good / defaults).",
    )
    p.add_argument("--dry-run", action="store_true", help="Validate only; do not write mod.")
    args = p.parse_args(argv)
    cfg_path = args.config if args.config is not None else _default_config_path()
    if not cfg_path.is_file():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 1
    cfg = load_mod_injector_config(cfg_path)
    filt = None
    if args.goods:
        filt = {x.strip() for x in args.goods.split(",") if x.strip()}
    banner("mod_injector: MMR broadcast to EU5 mod")
    try:
        return run(cfg, goods_filter=filt, cli_scale=args.scale, dry_run=args.dry_run)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
