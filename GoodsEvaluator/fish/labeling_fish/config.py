"""Load fish runner settings from a GoodsEvaluator YAML (Features + layout paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from feature_generation.config import FeatureGeneratorConfig, load_feature_generator_config
from llm_client.config import LabelingModelConfig, load_labeling_model_config


def labeling_fish_package_dir() -> Path:
    """Directory containing this package (``.../labeling_fish``)."""
    return Path(__file__).resolve().parent


def default_fish_config_in_repo() -> Path:
    """
    ``.../GoodsEvaluator/fish/config.yaml`` next to the ``labeling_fish`` package.

    Walks parents of :func:`labeling_fish_package_dir` so the path stays correct in a
    dev checkout, when ``labeling_fish`` lives in ``.../fish/labeling_fish/`` (not in a
    flat ``site-packages`` layout without a `fish` directory).
    """
    d = labeling_fish_package_dir()
    cur: Path = d
    for _ in range(16):
        if cur.name == "fish" and (cur / "config.yaml").is_file():
            return (cur / "config.yaml").resolve()
        nested = cur / "GoodsEvaluator" / "fish" / "config.yaml"
        if nested.is_file():
            return nested.resolve()
        if cur == cur.parent:
            break
        cur = cur.parent
    return (d.parent / "config.yaml").resolve()


def resolve_fish_config_yaml() -> Path:
    """
    Path to the fish evaluator YAML, without requiring CLI arguments.

    Order:

    1. ``PROSPER_LABELING_FISH_CONFIG`` or ``LABELING_FISH_CONFIG`` (file path).
    2. ``<cwd>/config.yaml`` if it exists (e.g. you ``cd`` into ``GoodsEvaluator/fish``).
    3. ``<cwd>/GoodsEvaluator/fish/config.yaml`` if it exists (e.g. you run from the repo root).
    4. :func:`default_fish_config_in_repo` (same folder as the installed ``labeling_fish`` package).
    """
    for var in ("PROSPER_LABELING_FISH_CONFIG", "LABELING_FISH_CONFIG"):
        raw = os.environ.get(var, "").strip()
        if raw:
            p = Path(raw).expanduser()
            return p.resolve() if p.is_absolute() else (Path.cwd() / p).resolve()
    a = Path.cwd() / "config.yaml"
    if a.is_file():
        return a.resolve()
    b = Path.cwd() / "GoodsEvaluator" / "fish" / "config.yaml"
    if b.is_file():
        return b.resolve()
    return default_fish_config_in_repo().resolve()


@dataclass(frozen=True)
class FishLabelingPaths:
    """Paths resolved relative to the directory containing the evaluator YAML (unless absolute)."""

    config_yaml: Path
    goods_data_dir: Path
    baseline_parquet: Path
    openskill_window_size: int
    results_filename: str
    reset_data: bool

    @property
    def config_dir(self) -> Path:
        return self.config_yaml.parent

    @property
    def runs_parquet(self) -> Path:
        return self.goods_data_dir / "fish_ranking_runs.parquet"

    @property
    def results_parquet(self) -> Path:
        return self.goods_data_dir / self.results_filename

    def stability_runs_path(self, filename: str) -> Path:
        return self.goods_data_dir / filename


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
    fn = str(tc.get("result_filename", tc.get("stability_result_filename", "fish_stability_runs.parquet"))).strip() or "fish_stability_runs.parquet"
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


def load_fish_labeling_config(yaml_path: Path | str) -> FishLabelingPaths:
    """Parse ``goods_data_dir``, ``baseline_parquet``, ``results_filename``, ``openskill_window_size``."""
    p = Path(yaml_path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    base = p.parent
    gq = raw.get("goods_data_dir")
    if gq is None or not str(gq).strip():
        raise ValueError(f"{p}: goods_data_dir is required")
    bq = raw.get("baseline_parquet") or raw.get("baselineParquet")
    if bq is None or not str(bq).strip():
        bq = "../../base_data/locations_with_raw_material.parquet"
    w = raw.get("openskill_window_size", raw.get("open_skill_window_size", 5))
    if w is None:
        w = 5
    if not isinstance(w, (int, float)) or int(w) < 1:
        raise TypeError(f"{p}: openskill_window_size must be a positive int")
    rf = str(raw.get("results_filename", raw.get("resultsFilename", "fish_labels.parquet"))).strip()
    if not rf:
        rf = "fish_labels.parquet"
    if "/" in rf or "\\" in rf or rf in {".", ".."}:
        raise ValueError(f"{p}: results_filename must be a plain filename, got {rf!r}")
    rd = raw.get("reset_data", raw.get("resetData", False))
    if isinstance(rd, str):
        reset_data = rd.strip().lower() in {"1", "true", "yes", "on"}
    else:
        reset_data = bool(rd)
    return FishLabelingPaths(
        config_yaml=p,
        goods_data_dir=_resolve(str(gq), base),
        baseline_parquet=_resolve(str(bq), base),
        openskill_window_size=int(w),
        results_filename=rf,
        reset_data=reset_data,
    )


def feature_and_llm_config(yaml_path: Path | str) -> tuple[FeatureGeneratorConfig, LabelingModelConfig]:
    """Return (FeatureGeneratorConfig, LabelingModelConfig) from the same file."""
    yp = Path(yaml_path)
    return load_feature_generator_config(yp), load_labeling_model_config(yp)
