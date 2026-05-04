"""Load goods labeler settings from a GoodsEvaluator YAML (``location_features`` + layout paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from feature_generation.config import FeatureGeneratorConfig, load_feature_generator_config
from llm_client.config import LabelingModelConfig, load_labeling_model_config

# Defaults for --calibrate when evaluator YAML omits keys (see load_calibration_scheduler_config).
DEFAULT_CALIBRATION_BUDGET_SECONDS: float = 1200.0
DEFAULT_CALIBRATION_POOL_SIZE: int = 30
DEFAULT_CALIBRATION_GRID: tuple[int, ...] = (2, 4, 7, 10, 13, 17, 23, 30)


def goods_labeler_package_dir() -> Path:
    """Directory containing this package (``.../goods_labeler``)."""
    return Path(__file__).resolve().parent


def resolve_config_yaml(*, explicit: Path | str | None = None) -> Path:
    """
    Path to the evaluator YAML.

    Order:

    1. *explicit* (e.g. from ``python -m goods_labeler --config path``).
    2. ``GOODS_LABELER_CONFIG`` (file path).
    3. ``<cwd>/config.yaml`` if it exists (e.g. you ``cd`` into ``GoodsEvaluator/fish``).

    Raises:
        FileNotFoundError: if no config can be resolved.
    """
    if explicit is not None and str(explicit).strip():
        p = Path(str(explicit).strip()).expanduser()
        out = p.resolve() if p.is_absolute() else (Path.cwd() / p).resolve()
        if not out.is_file():
            raise FileNotFoundError(f"Config not found: {out}")
        return out
    raw = os.environ.get("GOODS_LABELER_CONFIG", "").strip()
    if raw:
        p = Path(raw).expanduser()
        out = p.resolve() if p.is_absolute() else (Path.cwd() / p).resolve()
        if not out.is_file():
            raise FileNotFoundError(f"GOODS_LABELER_CONFIG not found: {out}")
        return out
    a = Path.cwd() / "config.yaml"
    if a.is_file():
        return a.resolve()
    raise FileNotFoundError(
        "No goods labeler config found. Either:\n"
        "  - cd into a good folder that contains config.yaml, or\n"
        "  - pass --config path/to/config.yaml, or\n"
        "  - set GOODS_LABELER_CONFIG to a config file path."
    )


@dataclass(frozen=True)
class LabelingPaths:
    """Paths resolved relative to the directory containing the evaluator YAML (unless absolute)."""

    config_yaml: Path
    goods_data_dir: Path
    baseline_parquet: Path
    openskill_window_size: int
    results_filename: str
    runs_filename: str
    reset_data: bool
    trade_good: str

    @property
    def config_dir(self) -> Path:
        return self.config_yaml.parent

    @property
    def runs_parquet(self) -> Path:
        return self.goods_data_dir / self.runs_filename

    @property
    def results_parquet(self) -> Path:
        return self.goods_data_dir / self.results_filename

    @property
    def calibration_yaml(self) -> Path:
        """Written by ``--calibrate``; read by production sessions for prompt-size scheduling."""
        return self.goods_data_dir / "calibration.yaml"

    @property
    def calibration_runs_parquet(self) -> Path:
        """Ephemeral calibration trial log (cleared at each ``--calibrate`` run)."""
        return self.goods_data_dir / "calibration_runs.parquet"

    def stability_runs_path(self, filename: str) -> Path:
        return self.goods_data_dir / filename


@dataclass(frozen=True)
class CalibrationSchedulerConfig:
    """Optional ``calibration_config`` in evaluator YAML (defaults for ``--calibrate``)."""

    budget_seconds: float = DEFAULT_CALIBRATION_BUDGET_SECONDS
    pool_size: int | None = None
    grid: tuple[int, ...] | None = None
    alpha: float = 2.0


def load_calibration_scheduler_config(yaml_path: Path | str) -> CalibrationSchedulerConfig:
    p = Path(yaml_path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return CalibrationSchedulerConfig()
    cc = raw.get("calibration_config") or raw.get("calibrationConfig")
    if not isinstance(cc, dict):
        return CalibrationSchedulerConfig()
    budget = cc.get("budget_seconds", cc.get("budgetSeconds", DEFAULT_CALIBRATION_BUDGET_SECONDS))
    budget_f = float(budget) if budget is not None else DEFAULT_CALIBRATION_BUDGET_SECONDS
    ps = cc.get("pool_size", cc.get("poolSize"))
    pool_size = None if ps is None else int(ps)
    grid_raw = cc.get("grid")
    grid: tuple[int, ...] | None = None
    if isinstance(grid_raw, (list, tuple)) and grid_raw:
        grid = tuple(int(x) for x in grid_raw)
    alpha = float(cc.get("alpha", 2.0))
    return CalibrationSchedulerConfig(
        budget_seconds=max(30.0, budget_f),
        pool_size=pool_size,
        grid=grid,
        alpha=max(0.1, alpha),
    )


@dataclass(frozen=True)
class TestingStabilityConfig:
    """
    *Base stability*: the same system+user prompt is sent ``identical_prompt_repeats`` times
    to measure model variance; no OpenSkill updates, separate Parquet.
    """

    identical_prompt_repeats: int
    fixed_prompt_seed: int | None
    result_filename: str


def load_testing_stability_config(yaml_path: Path | str) -> TestingStabilityConfig | None:
    """
    If ``testing_config.identical_prompt_repeats`` (alias ``runs``) is > 0, return the config; else None.
    """
    p = Path(yaml_path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    tg = str(raw.get("trade_good", raw.get("tradeGood", "good"))).strip()
    if not tg:
        tg = "good"
    tc = raw.get("testing_config") or raw.get("testingConfig")
    if not isinstance(tc, dict):
        return None
    rep = tc.get("identical_prompt_repeats", tc.get("runs"))
    if rep is None:
        return None
    if not isinstance(rep, (int, float)) or int(rep) < 1:
        return None
    seed = tc.get("fixed_prompt_seed", tc.get("fixed_seed"))
    if seed is not None and (not isinstance(seed, (int, float)) or int(seed) < 0):
        raise TypeError(f"{p}: testing_config.fixed_prompt_seed must be a non-negative int or null")
    fn_raw = tc.get("result_filename", tc.get("stability_result_filename"))
    if fn_raw is None or not str(fn_raw).strip():
        fn = f"{tg}_stability_runs.parquet"
    else:
        fn = str(fn_raw).strip() or f"{tg}_stability_runs.parquet"
    if "/" in fn or "\\" in fn or fn in {".", ".."}:
        raise ValueError(f"{p}: testing_config.result_filename must be a plain filename, got {fn!r}")
    return TestingStabilityConfig(
        identical_prompt_repeats=int(rep),
        fixed_prompt_seed=None if seed is None else int(seed),
        result_filename=fn,
    )


def _resolve(p: str | None, base: Path) -> Path:
    if p is None or (isinstance(p, str) and not p.strip()):
        raise ValueError("path is empty")
    path = Path(p.strip())
    if not path.is_absolute():
        return (base / path).resolve()
    return path


def load_labeling_config(yaml_path: Path | str) -> LabelingPaths:
    """Parse paths, ``runs_filename``, ``results_filename``, ``openskill_window_size``, ``trade_good``."""
    p = Path(yaml_path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    base = p.parent
    tg = str(raw.get("trade_good", raw.get("tradeGood", "good"))).strip()
    if not tg:
        tg = "good"
    gq = raw.get("goods_data_dir")
    if gq is None or not str(gq).strip():
        gq = f"../../goods_data/{tg}"
    bq = raw.get("baseline_parquet") or raw.get("baselineParquet")
    if bq is None or not str(bq).strip():
        bq = "../../base_data/locations_with_raw_material.parquet"
    w = raw.get("openskill_window_size", raw.get("open_skill_window_size", 5))
    if w is None:
        w = 5
    if not isinstance(w, (int, float)) or int(w) < 1:
        raise TypeError(f"{p}: openskill_window_size must be a positive int")
    res_raw = raw.get("results_filename", raw.get("resultsFilename"))
    if res_raw is None or not str(res_raw).strip():
        rf = f"{tg}_labels.parquet"
    else:
        rf = str(res_raw).strip() or f"{tg}_labels.parquet"
    if "/" in rf or "\\" in rf or rf in {".", ".."}:
        raise ValueError(f"{p}: results_filename must be a plain filename, got {rf!r}")
    run_raw = raw.get("runs_filename", raw.get("runsFilename"))
    if run_raw is None or not str(run_raw).strip():
        runf = f"{tg}_ranking_runs.parquet"
    else:
        runf = str(run_raw).strip() or f"{tg}_ranking_runs.parquet"
    if "/" in runf or "\\" in runf or runf in {".", ".."}:
        raise ValueError(f"{p}: runs_filename must be a plain filename, got {runf!r}")
    rd = raw.get("reset_data", raw.get("resetData", False))
    if isinstance(rd, str):
        reset_data = rd.strip().lower() in {"1", "true", "yes", "on"}
    else:
        reset_data = bool(rd)
    return LabelingPaths(
        config_yaml=p,
        goods_data_dir=_resolve(str(gq), base),
        baseline_parquet=_resolve(str(bq), base),
        openskill_window_size=int(w),
        results_filename=rf,
        runs_filename=runf,
        reset_data=reset_data,
        trade_good=tg,
    )


def feature_and_llm_config(yaml_path: Path | str) -> tuple[FeatureGeneratorConfig, LabelingModelConfig]:
    """Return (FeatureGeneratorConfig, LabelingModelConfig) from the same file."""
    yp = Path(yaml_path)
    return load_feature_generator_config(yp), load_labeling_model_config(yp)
