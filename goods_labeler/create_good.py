"""CLI: copy ``GoodsEvaluator/<template>/`` → ``GoodsEvaluator/<new_good>/`` and normalize YAML."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml
from yaml.representer import SafeRepresenter

_GOOD_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class _EvaluatorYamlDumper(yaml.SafeDumper):
    """Keep short strings like ``separator: \"\\n\"`` as double-quoted (not folded blocks)."""


def _represent_str_for_evaluator_yaml(dumper: yaml.SafeDumper, data: str) -> yaml.nodes.ScalarNode:
    if any(ch in data for ch in "\n\r\t"):
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style='"')
    return SafeRepresenter.represent_str(dumper, data)


_EvaluatorYamlDumper.add_representer(str, _represent_str_for_evaluator_yaml)


def _repo_root_from_path(start: Path) -> Path:
    p = start.resolve()
    for d in [p, *p.parents]:
        if (d / "pyproject.toml").is_file() and (d / "GoodsEvaluator").is_dir():
            return d
    raise FileNotFoundError(
        "Could not find repo root (need pyproject.toml and GoodsEvaluator/). "
        f"Started from {p}"
    )


def default_template_dir(repo: Path) -> Path:
    for name in ("wheat", "fish"):
        d = repo / "GoodsEvaluator" / name
        if (d / "config.yaml").is_file() and (d / "prompt.py").is_file():
            return d
    raise FileNotFoundError(f"No evaluator template under {repo / 'GoodsEvaluator'}")


def _strip_auto_path_fields(raw: dict[str, Any]) -> None:
    """Let :func:`load_labeling_config` derive paths/filenames from ``trade_good``."""
    for k in (
        "goods_data_dir",
        "goodsDataDir",
        "runs_filename",
        "runsFilename",
        "results_filename",
        "resultsFilename",
    ):
        raw.pop(k, None)
    tc = raw.get("testing_config") or raw.get("testingConfig")
    if isinstance(tc, dict):
        tc.pop("result_filename", None)
        tc.pop("stability_result_filename", None)


def _validate_segment(name: str, *, what: str) -> str:
    n = name.strip().lower()
    if not _GOOD_NAME.match(n):
        raise argparse.ArgumentTypeError(
            f"{what} must match {_GOOD_NAME.pattern} (lowercase a-z, digits, underscore), got {name!r}"
        )
    return n


def run_create_good(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="python -m goods_labeler create-good",
        description="Copy a GoodsEvaluator template folder and set trade_good; paths use config defaults.",
    )
    p.add_argument(
        "new_good",
        type=lambda s: _validate_segment(s, what="new_good"),
        help="New evaluator folder name and trade_good (e.g. rice).",
    )
    p.add_argument(
        "--from",
        dest="from_good",
        default=None,
        metavar="GOOD",
        type=lambda s: _validate_segment(s, what="--from"),
        help="Template good under GoodsEvaluator/ (default: first of wheat, fish).",
    )
    p.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Repository root (default: discover from cwd).",
    )
    args = p.parse_args(argv)

    root = Path(args.repo).resolve() if args.repo is not None else _repo_root_from_path(Path.cwd())
    goods_root = root / "GoodsEvaluator"

    if args.from_good:
        src = goods_root / args.from_good
    else:
        src = default_template_dir(root)
    if not src.is_dir():
        print(f"Template directory not found: {src}", file=sys.stderr)
        return 1

    dst = goods_root / args.new_good
    if dst.exists():
        print(f"Refusing to overwrite existing path: {dst}", file=sys.stderr)
        return 1

    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    cfg_path = dst / "config.yaml"
    if not cfg_path.is_file():
        print(f"Missing config after copy: {cfg_path}", file=sys.stderr)
        shutil.rmtree(dst, ignore_errors=True)
        return 1

    raw_any = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_any, dict):
        print(f"{cfg_path}: top level must be a mapping", file=sys.stderr)
        shutil.rmtree(dst, ignore_errors=True)
        return 1
    raw: dict[str, Any] = raw_any
    raw["trade_good"] = args.new_good
    _strip_auto_path_fields(raw)

    cfg_path.write_text(
        yaml.dump(
            raw,
            Dumper=_EvaluatorYamlDumper,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        ),
        encoding="utf-8",
    )

    old_good = src.name
    # .ipynb JSON stores embedded Python with escaped quotes: \", not literal ".
    needle = (
        'os.environ.setdefault(\\"GOODS_EVALUATOR_GOOD\\", \\"' + old_good + '\\")'
    )
    replacement = (
        'os.environ.setdefault(\\"GOODS_EVALUATOR_GOOD\\", \\"' + args.new_good + '\\")'
    )
    for nb_path in dst.rglob("*.ipynb"):
        txt = nb_path.read_text(encoding="utf-8")
        if needle not in txt:
            continue
        nb_path.write_text(txt.replace(needle, replacement), encoding="utf-8")

    print(f"Created {dst}")
    print(f"  trade_good={args.new_good!r} (template {src.name})")
    print("  Removed explicit goods_data_dir / runs_filename / results_filename so defaults apply.")
    print("  Edit location_features and prompt.py for the new good.")
    return 0
