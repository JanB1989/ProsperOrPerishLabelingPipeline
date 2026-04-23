from __future__ import annotations

import sys
from pathlib import Path

from .config import load_labeling_config, load_testing_stability_config, resolve_config_yaml
from .persist import clear_goods_data_parquets
from .printout import print_run_out
from .run import run_base_stability, run_labeling_session

_RESET_FLAGS = frozenset({"--reset-data", "--reset_data"})
_STABILITY_FLAGS = frozenset({"--stability", "--stability-run"})
_VERBOSE_FLAGS = frozenset({"--verbose", "-v"})


def _usage() -> None:
    print(
        "Usage: python -m goods_labeler [--config PATH] [--reset-data] [--verbose]\n"
        "       python -m goods_labeler [--config PATH] --stability [--reset-data] [--verbose]",
        file=sys.stderr,
    )
    print(
        "  Default: continuous production labeling (OpenSkill + ranking runs Parquet) until Ctrl+C.\n"
        "  --stability: run testing_config identical_prompt_repeats only (separate parquet, no OpenSkill update).\n"
        "  --reset-data: delete all *.parquet in goods_data_dir once at start.\n"
        "  --verbose: print full JSON for each round (default mode only; very noisy).\n"
        "  --config: evaluator YAML (default: ./config.yaml or GOODS_LABELER_CONFIG).",
        file=sys.stderr,
    )


def _parse_argv(argv: list[str]) -> tuple[Path | None, bool | None, bool, bool, list[str]]:
    reset_cli: bool | None = None
    stability = False
    verbose = False
    config_path: Path | None = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in _RESET_FLAGS:
            reset_cli = True
        elif a in _STABILITY_FLAGS:
            stability = True
        elif a in _VERBOSE_FLAGS:
            verbose = True
        elif a in ("--config", "-c"):
            if i + 1 >= len(argv):
                return (None, None, False, False, ["missing value for --config"])
            config_path = Path(argv[i + 1])
            i += 1
        else:
            return (None, None, False, False, [a])
        i += 1
    return (config_path, reset_cli, stability, verbose, [])


def main() -> int:
    argv = [a for a in sys.argv[1:] if a]
    if any(x in ("-h", "--help") for x in argv):
        _usage()
        return 0
    config_path, reset_cli, stability, verbose, rest = _parse_argv(argv)
    if rest:
        _usage()
        return 2
    try:
        cfg = resolve_config_yaml(explicit=config_path)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 1

    if stability:
        st = load_testing_stability_config(cfg)
        if st is None:
            print(
                f"{cfg}: --stability requires testing_config.identical_prompt_repeats (or runs) >= 1",
                file=sys.stderr,
            )
            return 2
        paths = load_labeling_config(cfg)
        do_reset = paths.reset_data if reset_cli is None else reset_cli
        if do_reset:
            clear_goods_data_parquets(paths.goods_data_dir)
        out = run_base_stability(cfg, _paths=paths)
        print_run_out(out)
        ok = all(r.get("parse_ok") for r in out)
        return 0 if ok and out else 2

    run_labeling_session(cfg, reset_data_override=reset_cli, verbose=verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
