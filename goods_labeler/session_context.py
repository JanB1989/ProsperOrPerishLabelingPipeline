"""Process-wide production labeling session flags (calibration artifact selection)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .calibration import CalibrationResult

_calibration: "CalibrationResult | None" = None
_use_calibrated: bool = False
_session_configured: bool = False


def configure_production_calibration(
    result: "CalibrationResult | None",
    *,
    use_calibrated: bool,
) -> None:
    """Called once per production session / single round after validating ``calibration.yaml``."""
    global _calibration, _use_calibrated, _session_configured
    _calibration = result
    _use_calibrated = bool(use_calibrated and result is not None)
    _session_configured = True


def get_production_calibration() -> tuple["CalibrationResult | None", bool]:
    """Return ``(calibration_result_or_none, use_calibrated_scheduler)``."""
    return _calibration, _use_calibrated


def clear_production_calibration() -> None:
    global _calibration, _use_calibrated, _session_configured
    _calibration = None
    _use_calibrated = False
    _session_configured = False


def is_calibration_session_configured() -> bool:
    return _session_configured
