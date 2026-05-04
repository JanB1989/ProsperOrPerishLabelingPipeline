"""Resolve an evaluator ``config.yaml`` for notebooks and tooling (no YAML schema load)."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_evaluator_config_yaml(*, cwd: Path | None = None) -> Path:
    """
    Find ``GoodsEvaluator/<good>/config.yaml``.

    Resolution order:

    1. ``GOODS_LABELER_CONFIG`` if set to an existing file.
    2. Walk *cwd* (default ``Path.cwd()``) upward for a directory that contains both
       ``config.yaml`` and ``prompt.py`` (typical when the Jupyter cwd is the good folder).
    3. From the repo root (first ancestor with ``pyproject.toml`` + ``GoodsEvaluator/``):
       - If ``GOODS_EVALUATOR_GOOD`` is set, use ``GoodsEvaluator/<that>/config.yaml``.
       - Else prefer ``wheat`` then ``fish`` if present (same defaults as ``create-good``).
       - Else the lexicographically first subfolder of ``GoodsEvaluator`` that has ``config.yaml``.
    """
    env = os.environ.get("GOODS_LABELER_CONFIG", "").strip()
    if env:
        p = Path(env).expanduser()
        out = p.resolve() if p.is_absolute() else (Path.cwd() / p).resolve()
        if out.is_file():
            return out
        raise FileNotFoundError(f"GOODS_LABELER_CONFIG is not an existing file: {out}")

    base = (cwd or Path.cwd()).resolve()
    for cand in [base, *base.parents]:
        c = cand / "config.yaml"
        if c.is_file() and (cand / "prompt.py").is_file():
            return c.resolve()

    for root in [base, *base.parents]:
        if (root / "pyproject.toml").is_file() and (root / "GoodsEvaluator").is_dir():
            gev = root / "GoodsEvaluator"
            pick = os.environ.get("GOODS_EVALUATOR_GOOD", "").strip().lower()
            if pick:
                sub = gev / pick
                cfg = sub / "config.yaml"
                if cfg.is_file() and (sub / "prompt.py").is_file():
                    return cfg.resolve()
                raise FileNotFoundError(
                    f"GOODS_EVALUATOR_GOOD={pick!r} but {cfg} (with prompt.py) not found under {gev}"
                )
            for name in ("wheat", "fish"):
                sub = gev / name
                cfg = sub / "config.yaml"
                if cfg.is_file():
                    return cfg.resolve()
            candidates = sorted(
                (d for d in gev.iterdir() if d.is_dir() and (d / "config.yaml").is_file()),
                key=lambda p: p.name.lower(),
            )
            if candidates:
                return (candidates[0] / "config.yaml").resolve()
            raise FileNotFoundError(f"No evaluator under {gev}")
    raise FileNotFoundError(
        "Could not resolve evaluator config.yaml. Set GOODS_LABELER_CONFIG, cd into "
        "GoodsEvaluator/<good>/, or run from the repo root with GoodsEvaluator/ present."
    )
