"""MMR broadcast, scaling, validation, and EU5 mod writer for Prosper or Perish Farming."""

from __future__ import annotations

from mod_injector.broadcast import broadcast_to_locations, compute_mmr_table, scores_for_good
from mod_injector.config import ModInjectorConfig, load_mod_injector_config
from mod_injector.scaling import ScaleMode, apply_scale
from mod_injector.validation import CoverageReport, check_hash_broadcast_consistency, check_raw_material_coverage
from mod_injector.writer import build_location_to_goods, write_mod

__all__ = [
    "ModInjectorConfig",
    "load_mod_injector_config",
    "compute_mmr_table",
    "broadcast_to_locations",
    "scores_for_good",
    "ScaleMode",
    "apply_scale",
    "check_hash_broadcast_consistency",
    "check_raw_material_coverage",
    "CoverageReport",
    "build_location_to_goods",
    "write_mod",
]
