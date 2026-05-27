"""CLI: broadcast MMR, scale, validate, write Prosper or Perish Farming mod."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import cast

import polars as pl

from feature_generation.baseline_parquet import DEALBREAKER_COLUMN
from feature_generation.config import load_feature_generator_config
from goods_labeler.location_templates import (
    EvaluatorSpec,
    annotate_location_template_changes,
    apply_location_template_overlay,
    canonical_tags_for_good,
    detect_location_template_changes,
    load_current_location_templates,
)
from mod_injector.broadcast import (
    apply_dealbreaker_productivity,
    broadcast_to_locations,
    compute_mmr_table,
    keep_scores_for_raw_material_rows,
)
from mod_injector.cli_feedback import banner, bullet, done_summary, kv, phase, subbanner
from mod_injector.config import ModInjectorConfig, load_mod_injector_config
from mod_injector.readiness import check_good_readiness
from mod_injector.scaling import ScaleMode, apply_scale
from mod_injector.validation import (
    check_export_raw_material_coverage,
    check_hash_broadcast_consistency,
    check_raw_material_coverage,
)
from mod_injector.writer import build_location_to_goods, write_managed_mod, write_mod
from prosper_or_perish_population_capacity.staple_capacity import (
    StapleCapacityConfig,
    local_population_capacity_modifiers,
)
from prosper_or_perish_population_capacity.config import load_pipeline_config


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


def _null_productivity(cfg: ModInjectorConfig) -> float | None:
    raw = cfg.defaults.get("null_productivity", cfg.defaults.get("nullProductivity"))
    if raw is None:
        return None
    return float(raw)


def _raw_material_output_floor(cfg: ModInjectorConfig) -> float | None:
    raw = cfg.defaults.get(
        "raw_material_output_floor",
        cfg.defaults.get("rawMaterialOutputFloor"),
    )
    if raw is None:
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("raw_material_output_floor must be finite")
    return value


def _population_capacity_scale(cfg: ModInjectorConfig) -> StapleCapacityConfig:
    if cfg.population_capacity_config_path is None:
        return StapleCapacityConfig()
    pop_config = load_pipeline_config(cfg.population_capacity_config_path)
    return StapleCapacityConfig(
        capacity_min=pop_config.capacity_scale.minimum,
        capacity_max=pop_config.capacity_scale.maximum,
    )


def _apply_location_template_overlay_from_config(
    cfg: ModInjectorConfig,
    baseline: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, set[str]]]:
    if cfg.location_templates_path is None and cfg.location_templates_load_order is None:
        return baseline, {}
    templates, source = load_current_location_templates(
        location_templates_path=cfg.location_templates_path,
        load_order_path=cfg.location_templates_load_order,
        profile=cfg.location_templates_profile,
    )
    report = detect_location_template_changes(baseline, templates)
    overlaid = apply_location_template_overlay(baseline, templates)
    allowed_unactivated_by_good: dict[str, set[str]] = {}
    if not report.changes.is_empty():
        evaluator_by_good = {
            g.trade_good: EvaluatorSpec(g.trade_good, g.evaluator_config, enabled=g.enabled)
            for g in cfg.goods
            if g.enabled
        }
        annotated = annotate_location_template_changes(
            report.changes,
            overlaid_baseline=overlaid,
            evaluators=evaluator_by_good.values(),
        )
        targets_by_good: dict[str, set[str]] = {}
        for row in annotated.to_dicts():
            try:
                targets = json.loads(str(row["canonical_targets_json"]))
            except json.JSONDecodeError:
                targets = {}
            if not isinstance(targets, dict):
                continue
            for good, canonical in targets.items():
                targets_by_good.setdefault(str(good), set()).add(str(canonical))
        for good in targets_by_good:
            spec = evaluator_by_good.get(good)
            if spec is None:
                continue
            baseline_tags = canonical_tags_for_good(spec.evaluator_config, baseline)
            overlaid_tags = canonical_tags_for_good(spec.evaluator_config, overlaid)
            allowed_unactivated_by_good[good] = overlaid_tags - baseline_tags
    if report.changes.is_empty():
        bullet(
            "Location-template overlay: no modeled differences "
            f"from {', '.join(str(path) for path in source.paths)}"
        )
    else:
        field_counts = ", ".join(
            f"{field}={count}" for field, count in sorted(report.field_counts.items())
        )
        bullet(
            "Location-template overlay: "
            f"{report.changes.height:,} changed location(s); {field_counts or 'no modeled fields'}"
        )
    if report.unmodeled_current_fields:
        bullet(
            "Location-template overlay: unmodeled current field(s) ignored: "
            + ", ".join(report.unmodeled_current_fields)
        )
    return overlaid, allowed_unactivated_by_good


def run(
    cfg: ModInjectorConfig,
    *,
    goods_filter: set[str] | None,
    cli_scale: str | None,
    dry_run: bool,
) -> int:
    frames: list[pl.DataFrame] = []
    baseline_path = cfg.baseline_parquet
    if baseline_path is None or not baseline_path.is_file():
        raise FileNotFoundError(
            f"baseline_parquet missing or not found: {baseline_path}. Set baseline_parquet in {cfg.config_path}"
        )
    baseline = pl.read_parquet(baseline_path)
    baseline, allowed_unactivated_by_good = _apply_location_template_overlay_from_config(
        cfg,
        baseline,
    )
    selected = [
        g
        for g in cfg.goods
        if g.enabled and (goods_filter is None or g.trade_good in goods_filter)
    ]
    if not selected:
        print("ERROR: no goods selected or all disabled.", file=sys.stderr)
        return 1

    phase(1, 4, "Check labeling readiness")
    ready_goods = []
    skipped_goods: list[tuple[str, str]] = []
    for g in selected:
        if not g.evaluator_config.is_file():
            reason = f"evaluator config not found: {g.evaluator_config}"
            skipped_goods.append((g.trade_good, reason))
            bullet(f"SKIP {g.trade_good}: {reason}")
            continue
        try:
            readiness = check_good_readiness(
                trade_good=g.trade_good,
                evaluator_config=g.evaluator_config,
                baseline=baseline,
                allowed_unactivated_tags=allowed_unactivated_by_good.get(g.trade_good, set()),
            )
        except (FileNotFoundError, ValueError) as e:
            reason = str(e)
            skipped_goods.append((g.trade_good, reason))
            bullet(f"SKIP {g.trade_good}: {reason}")
            continue
        if readiness.ready:
            ready_goods.append(g)
            bullet(
                f"OK {g.trade_good}: parse-ok runs {readiness.parse_ok_runs}/{readiness.total_runs}; "
                f"activated {readiness.activated_tags}/{readiness.pool_tags}"
            )
        else:
            skipped_goods.append((g.trade_good, readiness.reason))
            bullet(
                f"SKIP {g.trade_good}: {readiness.reason}; "
                f"parse-ok runs {readiness.parse_ok_runs}/{readiness.total_runs}; "
                f"activated {readiness.activated_tags}/{readiness.pool_tags}"
            )
    if not ready_goods:
        print("ERROR: no goods passed labeling readiness; nothing to export.", file=sys.stderr)
        return 1

    phase(2, 4, "Broadcast + validate per ready good")
    exported_goods: list[str] = []
    failed_goods: list[tuple[str, str]] = []
    for g in ready_goods:
        mode, scale_args = _scale_for_good(cfg, g, cli_scale)
        mmr_mean_center = bool(cfg.defaults.get("mmr_mean_center", True))
        try:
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
            scaled = apply_dealbreaker_productivity(
                scaled,
                fgc,
                null_productivity=_null_productivity(cfg),
            )
            scaled = keep_scores_for_raw_material_rows(scaled)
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
            check_export_raw_material_coverage(
                sc,
                baseline,
                g.trade_good,
                strict=True,
                dealbreaker_col=DEALBREAKER_COLUMN,
            )
        except (FileNotFoundError, ValueError) as e:
            reason = str(e)
            failed_goods.append((g.trade_good, reason))
            bullet(f"FAIL {g.trade_good}: {reason}")
            continue
        frames.append(sc)
        exported_goods.append(g.trade_good)
        bullet(f"OK {g.trade_good}: broadcast + validation passed")
    if not frames:
        print("ERROR: no goods passed broadcast validation; nothing to export.", file=sys.stderr)
        return 1
    merged = pl.concat(frames, how="diagonal")
    phase(3, 4, "Build location modifier map")
    rd = int(cfg.defaults.get("round_decimals", 2))
    dz = bool(cfg.defaults.get("drop_zero_productivity", cfg.defaults.get("drop_zero_rows", True)))
    raw_material_output_floor = _raw_material_output_floor(cfg)
    loc_to_goods = build_location_to_goods(
        merged,
        round_decimals=rd,
        drop_zero=dz,
        raw_material_output_floor=raw_material_output_floor,
    )
    loc_to_capacity = local_population_capacity_modifiers(merged, config=_population_capacity_scale(cfg))
    if not loc_to_goods and not loc_to_capacity:
        print("ERROR: no location modifiers after rounding / drop zero and capacity calculation.", file=sys.stderr)
        return 1
    if dry_run:
        subbanner("Dry run (no mod write)")
        kv(
            [
                ("Distinct output locations", f"{len(loc_to_goods):,}"),
                ("Distinct capacity locations", f"{len(loc_to_capacity):,}"),
                ("Total keys", f"{sum(len(v) for v in loc_to_goods.values()):,}"),
                ("Goods", ", ".join(sorted({g for v in loc_to_goods.values() for g, _ in v}))),
            ]
        )
        return 0
    phase(4, 4, "Write mod")
    if cfg.managed_write_mode == "mod_root":
        mod_path = write_managed_mod(
            cfg.mod_output_dir / cfg.mod_name,
            loc_to_goods,
            extra_location_modifiers=loc_to_capacity,
            round_decimals=rd,
            modifier_prefix=cfg.modifier_prefix,
            generated_label=cfg.generated_label,
        )
    else:
        mod_path = write_mod(
            cfg.mod_output_dir,
            cfg.template_dir,
            cfg.mod_name,
            loc_to_goods,
            extra_location_modifiers=loc_to_capacity,
            round_decimals=rd,
            modifier_prefix=cfg.modifier_prefix,
            generated_label=cfg.generated_label,
            preserve_metadata=cfg.preserve_metadata,
        )
    done_summary(
        [
            ("Mod", cfg.mod_name),
            ("Path", str(mod_path)),
            ("Output locations", f"{len(loc_to_goods):,}"),
            ("Capacity locations", f"{len(loc_to_capacity):,}"),
            ("Exported goods", ", ".join(exported_goods)),
            ("Skipped goods", ", ".join(g for g, _ in skipped_goods) or "none"),
            ("Failed goods", ", ".join(g for g, _ in failed_goods) or "none"),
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
