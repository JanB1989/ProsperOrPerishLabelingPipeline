"""Create/update per-good dealbreaker CSV firewall tables."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

META_COLUMNS = ("name", "enabled", "productivity", "comment")


@dataclass(frozen=True)
class DealbreakerCsvSyncResult:
    path: Path
    columns: tuple[str, ...]
    added_columns: tuple[str, ...]
    removed_columns: tuple[str, ...]
    rows: int

    @property
    def changed(self) -> bool:
        return bool(self.added_columns or self.removed_columns)


def _resolve(path: str | Path, base: Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def _csv_path(config_yaml: Path, raw: dict[str, Any], explicit: Path | None) -> Path:
    if explicit is not None:
        return _resolve(explicit, Path.cwd())
    val = raw.get("dealbreaker_rules_csv") or raw.get("dealbreakerRulesCsv")
    if val is None or not str(val).strip():
        val = "dealbreakers.csv"
    return _resolve(str(val), config_yaml.parent)


def _config_feature_columns(config_yaml: Path, raw: dict[str, Any]) -> tuple[str, ...]:
    lf = raw.get("location_features") or raw.get("locationFeatures")
    if not isinstance(lf, dict) or not lf:
        raise ValueError(f"{config_yaml}: location_features must be a non-empty mapping")
    return tuple(str(k) for k in lf.keys())


def sync_dealbreaker_csv(
    config_yaml: Path | str,
    *,
    output: Path | None = None,
) -> DealbreakerCsvSyncResult:
    """Create/update dealbreaker CSV columns to match ``location_features`` exactly."""
    cfg = Path(config_yaml).resolve()
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{cfg}: top level must be a mapping")
    feature_columns = _config_feature_columns(cfg, raw)
    header = [*META_COLUMNS, *feature_columns]
    out = _csv_path(cfg, raw, output)
    rows: list[dict[str, str]] = []
    old_header: list[str] = []
    if out.is_file():
        with out.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            old_header = list(reader.fieldnames or [])
            for row in reader:
                rows.append({k: "" if v is None else str(v) for k, v in row.items()})
    old_feature_columns = [c for c in old_header if c not in META_COLUMNS]
    added = tuple(c for c in feature_columns if c not in old_feature_columns)
    removed = tuple(c for c in old_feature_columns if c not in feature_columns)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in header})
    return DealbreakerCsvSyncResult(
        path=out,
        columns=tuple(header),
        added_columns=added,
        removed_columns=removed,
        rows=len(rows),
    )
