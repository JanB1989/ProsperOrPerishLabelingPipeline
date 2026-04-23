from __future__ import annotations

import sys

from .config import load_fish_labeling_config, load_testing_stability_config, resolve_fish_config_yaml
from .persist import clear_goods_data_parquets
from .printout import print_fish_run_out
from .run import run_fish_base_stability, run_fish_labeling_session

_RESET_FLAGS = frozenset({"--reset-data", "--reset_data"})
_STABILITY_FLAGS = frozenset({"--stability", "--stability-run"})
_VERBOSE_FLAGS = frozenset({"--verbose", "-v"})


def _usage() -> None:
    print(
        "Usage: python -m labeling_fish [--reset-data] [--verbose]\n"
        "       python -m labeling_fish --stability [--reset-data] [--verbose]",
        file=sys.stderr,
    )
    print(
        "  Default: continuous production labeling (OpenSkill + fish_ranking_runs.parquet) until Ctrl+C.\n"
        "  --stability: run testing_config identical_prompt_repeats only (separate parquet, no OpenSkill update).\n"
        "  --reset-data: delete all *.parquet in goods_data_dir once at start.\n"
        "  --verbose: print full JSON for each round (default mode only; very noisy).",
        file=sys.stderr,
    )


def main() -> int:
    argv = [a for a in sys.argv[1:] if a]
    reset_cli: bool | None = None
    stability = False
    verbose = False
    rest: list[str] = []
    for a in argv:
        if a in _RESET_FLAGS:
            reset_cli = True
        elif a in _STABILITY_FLAGS:
            stability = True
        elif a in _VERBOSE_FLAGS:
            verbose = True
        else:
            rest.append(a)
    if rest:
        _usage()
        return 2
    cfg = resolve_fish_config_yaml()
    if not cfg.is_file():
        print(f"Config not found: {cfg}", file=sys.stderr)
        return 1

    if stability:
        st = load_testing_stability_config(cfg)
        if st is None:
            print(
                f"{cfg}: --stability requires testing_config.identical_prompt_repeats (or runs) >= 1",
                file=sys.stderr,
            )
            return 2
        paths = load_fish_labeling_config(cfg)
        do_reset = paths.reset_data if reset_cli is None else reset_cli
        if do_reset:
            clear_goods_data_parquets(paths.goods_data_dir)
        out = run_fish_base_stability(cfg, _paths=paths)
        print_fish_run_out(out)
        ok = all(r.get("parse_ok") for r in out)
        return 0 if ok and out else 2

    run_fish_labeling_session(cfg, reset_data_override=reset_cli, verbose=verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
