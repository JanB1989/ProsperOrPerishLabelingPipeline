"""Current ``location_templates.txt`` overlays and focused relabel helpers."""

from __future__ import annotations

import json
import math
import random
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import polars as pl
from openskill.models import PlackettLuce

from feature_generation.baseline_parquet import add_feature_hash_to_locations
from feature_generation.config import load_feature_generator_config
from goods_labeler.canonical_features import feature_canonical_maps_from_frame
from goods_labeler.config import feature_and_llm_config, load_labeling_config
from goods_labeler.openskill_state import rebuild_ratings_from_runs, shuffled_presentation
from goods_labeler.persist import load_runs
from goods_labeler.prepared import (
    build_static_ranking_request,
    load_labeling_pool,
    prepare_labeling_request,
)


MODELED_LOCATION_TEMPLATE_FIELDS: tuple[str, ...] = (
    "raw_material",
    "topography",
    "vegetation",
    "climate",
    "religion",
    "culture",
    "natural_harbor_suitability",
    "modifier",
)
LOCATION_TEMPLATES_RELATIVE_PATH = Path("in_game/map_data/location_templates.txt")

_LOCATION_TEMPLATE_RE = re.compile(
    r"^\s*(?P<key>[A-Za-z0-9_:.+-]+)\s*=\s*\{(?P<body>[^{}]*)\}\s*$"
)
_TOKEN_RE = re.compile(
    r"\b(?P<key>[A-Za-z0-9_:.+-]+)\s*=\s*(?P<value>[A-Za-z0-9_:.+-]+)"
)
_WINDOWS_DRIVE_RE = re.compile(r"^(?P<drive>[A-Za-z]):[\\/](?P<rest>.*)$")


@dataclass(frozen=True)
class LocationTemplateSource:
    """Resolved current template source files."""

    paths: tuple[Path, ...]
    profile: str


@dataclass(frozen=True)
class LocationTemplateChangeReport:
    """Data needed by CLI/reporting callers."""

    changes: pl.DataFrame
    field_counts: dict[str, int]
    unmodeled_current_fields: tuple[str, ...]


@dataclass(frozen=True)
class EvaluatorSpec:
    """Good-to-config binding for affected-good and canonical-target annotation."""

    trade_good: str
    evaluator_config: Path
    enabled: bool = True


@dataclass(frozen=True)
class FocusedRelabelResult:
    """Summary for one focused relabel good."""

    trade_good: str
    target_tags: tuple[str, ...]
    canonical_targets: tuple[str, ...]
    rounds_run: int
    complete: bool
    appearances: dict[str, int]
    sigma: dict[str, float]


def parse_location_templates_text(text: str) -> dict[str, dict[str, Any]]:
    """Parse flat EU5 location-template rows into ``location -> field -> value``."""
    templates: dict[str, dict[str, Any]] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = _LOCATION_TEMPLATE_RE.match(line)
        if match is None:
            continue
        values = {
            token.group("key"): _parse_template_value(token.group("value"))
            for token in _TOKEN_RE.finditer(match.group("body"))
        }
        templates[match.group("key")] = values
    return templates


def load_location_template_files(paths: Iterable[Path | str]) -> dict[str, dict[str, Any]]:
    """Load template files in order; later files replace earlier location rows."""
    merged: dict[str, dict[str, Any]] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        merged.update(parse_location_templates_text(path.read_text(encoding="utf-8-sig")))
    return merged


def location_template_paths_from_load_order(
    load_order_path: Path | str,
    *,
    profile: str = "constructor",
) -> LocationTemplateSource:
    """Resolve profile-ordered ``location_templates.txt`` paths from constructor load-order TOML."""
    path = Path(load_order_path).expanduser().resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    profiles = raw.get("profiles")
    if not isinstance(profiles, dict) or profile not in profiles:
        raise ValueError(f"{path}: profile {profile!r} not found")
    layer_names = profiles[profile]
    if not isinstance(layer_names, list | tuple):
        raise ValueError(f"{path}: profile {profile!r} must be a list")

    vanilla_root_raw = (
        raw.get("paths", {}).get("vanilla_root")
        if isinstance(raw.get("paths"), dict)
        else None
    )
    if not vanilla_root_raw:
        raise ValueError(f"{path}: missing [paths].vanilla_root")
    vanilla_root = _resolve_load_order_path(str(vanilla_root_raw), base)

    mods: dict[str, Path] = {}
    for item in raw.get("mods", []) or []:
        if not isinstance(item, dict):
            continue
        mod_id = str(item.get("id") or "").strip()
        root = item.get("root")
        if mod_id and root:
            mods[mod_id] = _resolve_load_order_path(str(root), base)

    paths: list[Path] = []
    for layer in layer_names:
        layer_id = str(layer)
        if layer_id == "vanilla":
            candidate = vanilla_root / "game" / LOCATION_TEMPLATES_RELATIVE_PATH
        else:
            if layer_id not in mods:
                raise ValueError(f"{path}: profile {profile!r} references unknown mod {layer_id!r}")
            candidate = mods[layer_id] / LOCATION_TEMPLATES_RELATIVE_PATH
        if candidate.is_file():
            paths.append(candidate)
    if not paths:
        raise FileNotFoundError(f"{path}: no location_templates.txt files found for profile {profile!r}")
    return LocationTemplateSource(paths=tuple(paths), profile=profile)


def load_current_location_templates(
    *,
    location_templates_path: Path | str | None = None,
    load_order_path: Path | str | None = None,
    profile: str = "constructor",
) -> tuple[dict[str, dict[str, Any]], LocationTemplateSource]:
    """Load current templates from a direct path or a load-order profile."""
    if location_templates_path is not None:
        path = Path(location_templates_path).expanduser().resolve()
        return load_location_template_files((path,)), LocationTemplateSource((path,), profile)
    if load_order_path is None:
        raise ValueError("location_templates_path or load_order_path is required")
    source = location_template_paths_from_load_order(load_order_path, profile=profile)
    return load_location_template_files(source.paths), source


def apply_location_template_overlay(
    baseline: pl.DataFrame,
    templates: Mapping[str, Mapping[str, Any]],
    *,
    fields: Sequence[str] = MODELED_LOCATION_TEMPLATE_FIELDS,
) -> pl.DataFrame:
    """Return ``baseline`` with current location-template field values overlaid by tag."""
    if "location_tag" not in baseline.columns or not templates:
        return baseline
    overlay_fields = [field for field in fields if field in baseline.columns]
    if not overlay_fields:
        return baseline

    rows: list[dict[str, Any]] = []
    for tag, values in templates.items():
        row: dict[str, Any] = {"location_tag": str(tag), "__location_template_seen": True}
        for field in overlay_fields:
            row[f"{field}__location_template"] = values.get(field)
        rows.append(row)
    if not rows:
        return baseline

    overlay = pl.DataFrame(rows)
    for field in overlay_fields:
        current = f"{field}__location_template"
        dtype = baseline.schema[field]
        if dtype.is_numeric():
            overlay = overlay.with_columns(pl.col(current).cast(dtype, strict=False))
        else:
            overlay = overlay.with_columns(pl.col(current).cast(pl.String))

    joined = baseline.join(overlay, on="location_tag", how="left")
    seen = pl.col("__location_template_seen").fill_null(False)
    exprs = [
        pl.when(seen)
        .then(pl.col(f"{field}__location_template"))
        .otherwise(pl.col(field))
        .alias(field)
        for field in overlay_fields
    ]
    drop_cols = ["__location_template_seen", *(f"{field}__location_template" for field in overlay_fields)]
    return joined.with_columns(exprs).drop([c for c in drop_cols if c in joined.columns])


def detect_location_template_changes(
    baseline: pl.DataFrame,
    templates: Mapping[str, Mapping[str, Any]],
    *,
    fields: Sequence[str] = MODELED_LOCATION_TEMPLATE_FIELDS,
) -> LocationTemplateChangeReport:
    """Compare baseline rows against current template values for modeled fields."""
    compare_fields = [field for field in fields if field in baseline.columns]
    template_fields = {
        str(field)
        for values in templates.values()
        for field in values.keys()
    }
    unmodeled = tuple(sorted(template_fields - set(compare_fields)))
    rows: list[dict[str, Any]] = []
    field_counts = {field: 0 for field in compare_fields}
    baseline_rows = baseline.select(
        [c for c in ("location_id", "location_tag", *compare_fields) if c in baseline.columns]
    ).to_dicts()
    for row in baseline_rows:
        tag = str(row["location_tag"])
        current = templates.get(tag)
        if current is None:
            continue
        changed: dict[str, dict[str, Any]] = {}
        for field in compare_fields:
            old_value = row.get(field)
            new_value = current.get(field)
            if not _values_equal(old_value, new_value):
                changed[field] = {
                    "old": _jsonable(old_value),
                    "new": _jsonable(new_value),
                }
                field_counts[field] += 1
        if not changed:
            continue
        changed_fields = tuple(changed.keys())
        rows.append(
            {
                "location_id": row.get("location_id"),
                "location_tag": tag,
                "changed_fields": "|".join(changed_fields),
                "changes_json": json.dumps(changed, sort_keys=True),
                "old_raw_material": _string_or_empty(row.get("raw_material")),
                "new_raw_material": _string_or_empty(current.get("raw_material")),
                "affected_goods": "",
                "canonical_targets_json": "{}",
                "canonical_feature_hashes_json": "{}",
                "labelable": False,
                "relabel_status": "unannotated",
            }
        )

    schema = {
        "location_id": pl.Int64,
        "location_tag": pl.String,
        "changed_fields": pl.String,
        "changes_json": pl.String,
        "old_raw_material": pl.String,
        "new_raw_material": pl.String,
        "affected_goods": pl.String,
        "canonical_targets_json": pl.String,
        "canonical_feature_hashes_json": pl.String,
        "labelable": pl.Boolean,
        "relabel_status": pl.String,
    }
    changes = pl.DataFrame(rows, schema=schema, strict=False) if rows else pl.DataFrame(schema=schema)
    return LocationTemplateChangeReport(
        changes=changes,
        field_counts={field: count for field, count in field_counts.items() if count},
        unmodeled_current_fields=unmodeled,
    )


def annotate_location_template_changes(
    changes: pl.DataFrame,
    *,
    overlaid_baseline: pl.DataFrame,
    evaluators: Sequence[EvaluatorSpec],
) -> pl.DataFrame:
    """Add affected-good and canonical-target columns to a change table."""
    if changes.is_empty():
        return changes
    enabled = {spec.trade_good: spec for spec in evaluators if spec.enabled}
    used_by_field: dict[str, set[str]] = {}
    for spec in enabled.values():
        fcfg = load_feature_generator_config(spec.evaluator_config)
        fields = set(fcfg.source_columns) | set(fcfg.dealbreaker_columns)
        for field in fields:
            used_by_field.setdefault(field, set()).add(spec.trade_good)

    canonical_cache: dict[str, dict[str, tuple[str, int]]] = {}
    rows: list[dict[str, Any]] = []
    for row in changes.to_dicts():
        changed_fields = [f for f in str(row["changed_fields"]).split("|") if f]
        affected: set[str] = set()
        if "raw_material" in changed_fields:
            for good in (row.get("old_raw_material"), row.get("new_raw_material")):
                if good and str(good) in enabled:
                    affected.add(str(good))
        for field in changed_fields:
            if field == "raw_material":
                continue
            affected.update(used_by_field.get(field, set()))

        tag = str(row["location_tag"])
        canonical_targets: dict[str, str] = {}
        canonical_hashes: dict[str, int] = {}
        for good in sorted(affected):
            if good not in canonical_cache:
                canonical_cache[good] = _canonical_targets_for_good(
                    enabled[good].evaluator_config,
                    overlaid_baseline,
                )
            canonical_info = canonical_cache[good].get(tag)
            if canonical_info:
                canonical, feature_hash = canonical_info
                canonical_targets[good] = canonical
                canonical_hashes[good] = feature_hash
        if canonical_targets:
            relabel_status = "pending"
        elif affected:
            relabel_status = "not_labelable"
        else:
            relabel_status = "no_relabel_needed"

        rows.append(
            {
                **row,
                "affected_goods": "|".join(sorted(affected)),
                "canonical_targets_json": json.dumps(canonical_targets, sort_keys=True),
                "canonical_feature_hashes_json": json.dumps(canonical_hashes, sort_keys=True),
                "labelable": bool(canonical_targets),
                "relabel_status": relabel_status,
            }
        )
    return pl.DataFrame(rows, schema=changes.schema, strict=False)


def prepare_focused_labeling_request(
    config_yaml: Path | str,
    target_canonical_tags: Sequence[str],
    *,
    baseline: pl.DataFrame,
    rng: random.Random,
):
    """Build a normal prompt with target canonical tags forced into the picked set."""
    yp = Path(config_yaml)
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    _, _, all_tags, tmap = load_labeling_pool(yp, fcfg, paths, baseline=baseline)
    allowed_targets = [tag for tag in dict.fromkeys(target_canonical_tags) if tag in tmap]
    if not allowed_targets:
        raise ValueError(f"{yp}: no target tags are in the overlaid labeling pool")

    normal = prepare_labeling_request(yp, fcfg, llm_cfg, paths, rng=rng, baseline=baseline)
    picked: list[str] = []
    for tag in allowed_targets:
        if tag not in picked:
            picked.append(tag)
        if len(picked) >= normal.n:
            break
    for tag in normal.shuff_tags:
        if tag not in picked:
            picked.append(tag)
        if len(picked) >= normal.n:
            break
    for tag in all_tags:
        if tag not in picked:
            picked.append(tag)
        if len(picked) >= normal.n:
            break
    if len(picked) < 2:
        raise ValueError(f"{yp}: focused prompt needs at least two labelable tags")
    return build_static_ranking_request(
        yp,
        fcfg,
        llm_cfg,
        paths,
        rng=rng,
        shuffled_tags=shuffled_presentation(picked, rng),
        baseline=baseline,
    )


def canonical_tags_for_good(
    evaluator_config: Path | str,
    baseline: pl.DataFrame,
) -> set[str]:
    """Return the canonical labeling pool tags for one evaluator against a baseline."""
    yp = Path(evaluator_config)
    fcfg = load_feature_generator_config(yp)
    _, fc, _, _ = load_labeling_pool(
        yp,
        fcfg,
        load_labeling_config(yp),
        baseline=baseline,
    )
    return set(fc.canonical_tags)


def run_focused_relabel_for_good(
    config_yaml: Path | str,
    *,
    target_location_tags: Sequence[str],
    baseline: pl.DataFrame,
    max_rounds: int = 100,
    min_target_appearances: int = 3,
    target_sigma_ratio: float = 0.85,
    rng: random.Random | None = None,
    ignore_stale_calibration: bool = False,
) -> FocusedRelabelResult:
    """Run focused production labeling rounds for one good until the target stop rule passes."""
    from goods_labeler.run import _setup_calibration_session, execute_labeling_request

    yp = Path(config_yaml)
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    fatal, warn = _setup_calibration_session(
        yp,
        paths,
        fcfg,
        llm_cfg,
        ignore_stale=ignore_stale_calibration,
    )
    if fatal:
        raise RuntimeError(fatal)
    if warn:
        print(warn)
    _, fc, all_tags, _ = load_labeling_pool(yp, fcfg, paths, baseline=baseline)
    canonical_targets = tuple(
        sorted(
            {
                fc.hash_to_canonical_tag[fc.tag_to_hash[tag]]
                for tag in target_location_tags
                if tag in fc.tag_to_hash
            }
        )
    )
    if not canonical_targets:
        return FocusedRelabelResult(
            trade_good=paths.trade_good,
            target_tags=tuple(target_location_tags),
            canonical_targets=(),
            rounds_run=0,
            complete=True,
            appearances={},
            sigma={},
        )

    rng = rng or random.Random()
    base_sigma = float(PlackettLuce().rating().sigma)
    target_sigma = base_sigma * float(target_sigma_ratio)
    rounds = 0
    appearances: dict[str, int] = {}
    sigma: dict[str, float] = {}

    while rounds < max_rounds:
        appearances, sigma = _focused_target_metrics(
            paths.runs_parquet,
            all_tags,
            canonical_targets,
            normalize_ranking_tags=fc.normalize_ranking_tags,
        )
        if _focused_targets_complete(
            canonical_targets,
            appearances=appearances,
            sigma=sigma,
            min_target_appearances=min_target_appearances,
            target_sigma=target_sigma,
        ):
            break
        ordered_targets = sorted(
            canonical_targets,
            key=lambda tag: (appearances.get(tag, 0), -sigma.get(tag, base_sigma), tag),
        )
        prepared = prepare_focused_labeling_request(
            yp,
            ordered_targets,
            baseline=baseline,
            rng=rng,
        )
        row = execute_labeling_request(
            llm_cfg,
            prepared,
            runs_path=paths.runs_parquet,
            update_openskill=True,
            labels_path=paths.results_parquet,
            extra_row_fields={"run_mode": "location_template_focused_relabel"},
        )
        rounds += 1
        status = "ok" if row.get("parse_ok") else "FAIL"
        print(
            f"[location-changes:{paths.trade_good}] round={rounds}/{max_rounds} "
            f"{status} targets={','.join(prepared.shuff_tags[:min(5, len(prepared.shuff_tags))])}",
            flush=True,
        )

    appearances, sigma = _focused_target_metrics(
        paths.runs_parquet,
        all_tags,
        canonical_targets,
        normalize_ranking_tags=fc.normalize_ranking_tags,
    )
    complete = _focused_targets_complete(
        canonical_targets,
        appearances=appearances,
        sigma=sigma,
        min_target_appearances=min_target_appearances,
        target_sigma=target_sigma,
    )
    return FocusedRelabelResult(
        trade_good=paths.trade_good,
        target_tags=tuple(target_location_tags),
        canonical_targets=canonical_targets,
        rounds_run=rounds,
        complete=complete,
        appearances={tag: appearances.get(tag, 0) for tag in canonical_targets},
        sigma={tag: sigma.get(tag, base_sigma) for tag in canonical_targets},
    )


def _focused_target_metrics(
    runs_path: Path,
    all_tags: Sequence[str],
    target_tags: Sequence[str],
    *,
    normalize_ranking_tags,
) -> tuple[dict[str, int], dict[str, float]]:
    runs = load_runs(runs_path)
    targets = set(target_tags)
    appearances = {tag: 0 for tag in target_tags}
    if not runs.is_empty() and "parse_ok" in runs.columns and "shuffled_location_tags" in runs.columns:
        for row in runs.filter(pl.col("parse_ok")).select("shuffled_location_tags").to_dicts():
            tags = row.get("shuffled_location_tags") or []
            normalized = normalize_ranking_tags(tags) if tags else []
            if normalized is None:
                continue
            for tag in set(normalized) & targets:
                appearances[tag] += 1
    model = PlackettLuce()
    ratings = rebuild_ratings_from_runs(
        model,
        runs,
        all_tags=list(all_tags),
        normalize_ranking_tags=normalize_ranking_tags,
    )
    sigma = {tag: float(ratings[tag].sigma) for tag in target_tags if tag in ratings}
    return appearances, sigma


def _focused_targets_complete(
    target_tags: Sequence[str],
    *,
    appearances: Mapping[str, int],
    sigma: Mapping[str, float],
    min_target_appearances: int,
    target_sigma: float,
) -> bool:
    if not target_tags:
        return True
    return all(
        appearances.get(tag, 0) >= min_target_appearances
        and sigma.get(tag, math.inf) <= target_sigma
        for tag in target_tags
    )


def _canonical_targets_for_good(
    evaluator_config: Path,
    baseline: pl.DataFrame,
) -> dict[str, tuple[str, int]]:
    fcfg = load_feature_generator_config(evaluator_config)
    df, fc, _, _ = load_labeling_pool(
        evaluator_config,
        fcfg,
        load_labeling_config(evaluator_config),
        baseline=baseline,
    )
    _ = df
    out: dict[str, tuple[str, int]] = {}
    for tag, feature_hash in fc.tag_to_hash.items():
        out[tag] = (fc.hash_to_canonical_tag[feature_hash], int(feature_hash))
    return out


def _parse_template_value(value: str) -> Any:
    value = value.strip()
    if value.startswith("goods:"):
        value = value.removeprefix("goods:")
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        if value.startswith("-") and value[1:].isdigit():
            return int(value)
        if value.isdigit():
            return int(value)
    except ValueError:
        pass
    return value


def _resolve_load_order_path(raw: str, base: Path) -> Path:
    raw = raw.strip()
    match = _WINDOWS_DRIVE_RE.match(raw)
    if match is not None:
        rest = match.group("rest").replace("\\", "/")
        return Path("/mnt") / match.group("drive").lower() / rest
    normalized = raw.replace("\\", "/")
    path = Path(normalized).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _values_equal(left: Any, right: Any) -> bool:
    if _is_null(left) and _is_null(right):
        return True
    if isinstance(left, int | float) or isinstance(right, int | float):
        try:
            return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False
    return str(left) == str(right)


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(math.isnan(value))
    except (TypeError, ValueError):
        return False


def _jsonable(value: Any) -> Any:
    if _is_null(value):
        return None
    if isinstance(value, int | float | str | bool):
        return value
    return str(value)


def _string_or_empty(value: Any) -> str:
    if _is_null(value):
        return ""
    return str(value)
