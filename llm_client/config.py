"""Load ``labeling_model_config`` from an evaluator YAML file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LabelingModelConfig:
    """
    Subset of evaluator YAML used for chat-completions calls.

    ``candidates_per_prompt`` is the **initial / cold-start / fallback** N used when the
    adaptive controller cannot decide (no history, or pool still contains any unplayed
    tag). ``candidates_per_prompt_min``/``_max`` bound the dynamic range; see
    :mod:`goods_labeler.adaptive_n`. ``adaptive_history_rounds`` is the rolling window
    over the ranking-runs Parquet (see ``runs_filename`` in the evaluator YAML) used to
    compute per-tag LLM/mu-prior upset rates.
    """

    model_name: str
    model_url: str
    api_key: str
    candidates_per_prompt: int
    candidates_per_prompt_min: int
    candidates_per_prompt_max: int
    adaptive_history_rounds: int
    temperature: float
    max_tokens: int
    thinking_mode: bool
    separator: str
    llm_attempts: int
    llm_retry_backoff: float


def load_labeling_model_config(path: Path | str) -> LabelingModelConfig:
    """Parse ``labeling_model_config`` from a ``config.yaml`` path."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at top level in {p}")
    block = raw.get("labeling_model_config") or raw.get("labelingModelConfig")
    if not isinstance(block, dict):
        raise ValueError(f"{p}: missing 'labeling_model_config' mapping")
    return _parse_labeling_block(block, path=p)


def _parse_labeling_block(block: dict[str, Any], *, path: Path) -> LabelingModelConfig:
    def req_str(key: str) -> str:
        v = block.get(key)
        if v is None or not str(v).strip():
            raise ValueError(f"{path}: labeling_model_config.{key} is required")
        return str(v).strip()

    def req_int(key: str, *, alt_keys: tuple[str, ...] = ()) -> int:
        for k in (key, *alt_keys):
            if k in block and block[k] is not None:
                v = block[k]
                if isinstance(v, bool):
                    raise TypeError(f"{path}: labeling_model_config.{k} must be int, not bool")
                return int(v)
        raise ValueError(f"{path}: labeling_model_config.{key} is required")

    def req_float(key: str) -> float:
        v = block.get(key)
        if v is None:
            raise ValueError(f"{path}: labeling_model_config.{key} is required")
        return float(v)

    def req_bool(key: str) -> bool:
        v = block.get(key)
        if v is None:
            raise ValueError(f"{path}: labeling_model_config.{key} is required")
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in {"1", "true", "yes", "on"}
        return bool(v)

    def opt_int(key: str, default: int) -> int:
        if key not in block or block[key] is None:
            return default
        v = block[key]
        if isinstance(v, bool):
            raise TypeError(f"{path}: labeling_model_config.{key} must be int, not bool")
        return int(v)

    candidates = req_int(
        "candidates_per_prompt",
        alt_keys=("canditates_per_prompt",),
    )
    n_min = opt_int("candidates_per_prompt_min", 2)
    n_max = opt_int("candidates_per_prompt_max", max(candidates, n_min))
    history_rounds = opt_int("adaptive_history_rounds", 30)
    if n_min < 2:
        raise ValueError(
            f"{path}: labeling_model_config.candidates_per_prompt_min must be >= 2 (got {n_min})"
        )
    if not (n_min <= candidates <= n_max):
        raise ValueError(
            f"{path}: labeling_model_config requires "
            f"candidates_per_prompt_min ({n_min}) <= candidates_per_prompt ({candidates}) "
            f"<= candidates_per_prompt_max ({n_max})"
        )
    if history_rounds < 1:
        raise ValueError(
            f"{path}: labeling_model_config.adaptive_history_rounds must be >= 1 "
            f"(got {history_rounds})"
        )
    sep = block.get("separator", "\n")
    if sep is None:
        sep = "\n"
    return LabelingModelConfig(
        model_name=req_str("model_name"),
        model_url=req_str("model_url"),
        api_key=req_str("api_key"),
        candidates_per_prompt=candidates,
        candidates_per_prompt_min=n_min,
        candidates_per_prompt_max=n_max,
        adaptive_history_rounds=history_rounds,
        temperature=req_float("temperature"),
        max_tokens=req_int("max_tokens"),
        thinking_mode=req_bool("thinking_mode"),
        separator=str(sep),
        llm_attempts=req_int("llm_attempts"),
        llm_retry_backoff=req_float("llm_retry_backoff"),
    )
