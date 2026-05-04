"""Load per-good ``prompt.py`` from the directory containing ``config.yaml``."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def load_prompt_module(config_dir: Path) -> types.ModuleType:
    """
    Import ``<config_dir>/prompt.py`` as an isolated module (no ``sys.path`` mutation).

    The module must define ``system_message()`` and
    ``build_user_message(*, n, shuffled_tags, df, features, trade_good)``.
    """
    path = Path(config_dir) / "prompt.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"prompt.py not found next to config.yaml (expected {path}). "
            "Each good folder must include a prompt.py beside config.yaml."
        )
    # Unique module name avoids collisions when switching goods in one process.
    key = abs(hash(str(path.resolve()))) % (10**9)
    mod_name = f"_goods_labeler_prompt_{path.parent.name}_{key}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    for fn in ("system_message", "build_user_message"):
        if not hasattr(mod, fn) or not callable(getattr(mod, fn)):
            raise TypeError(f"{path}: must define callable {fn}()")
    return mod
