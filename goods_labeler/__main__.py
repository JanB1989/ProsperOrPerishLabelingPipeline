from __future__ import annotations

import sys
from pathlib import Path

from .calibration import run_calibration
from .config import (
    load_calibration_scheduler_config,
    load_labeling_config,
    load_testing_stability_config,
    resolve_config_yaml,
)
from .create_good import run_create_good
from .persist import clear_goods_data_parquets
from .printout import print_run_out
from .run import run_base_stability, run_labeling_session

_RESET_FLAGS = frozenset({"--reset-data", "--reset_data"})
_STABILITY_FLAGS = frozenset({"--stability", "--stability-run"})
_VERBOSE_FLAGS = frozenset({"--verbose", "-v"})
_CALIBRATE_FLAGS = frozenset({"--calibrate", "--calibration"})
_IGNORE_STALE_FLAGS = frozenset(
    {"--ignore-stale-calibration", "--ignore_stale_calibration"}
)


def _usage() -> None:
    print(
        "Usage: python -m goods_labeler [--config PATH] [--reset-data] [--verbose]\n"
        "       python -m goods_labeler [--config PATH] --stability [--reset-data] [--verbose]\n"
        "       python -m goods_labeler [--config PATH] --calibrate [--budget-seconds N] "
        "[--calibration-pool-size N] [--reset-data]\n"
        "       python -m goods_labeler create-good [--from GOOD] [--repo DIR] NEW_GOOD",
        file=sys.stderr,
    )
    print(
        "  Default: continuous production labeling (OpenSkill + ranking runs Parquet) until Ctrl+C.\n"
        "  --stability: run testing_config identical_prompt_repeats only (separate parquet, no OpenSkill update).\n"
        "  --calibrate: timed LLM sweep; writes calibration.yaml (+ calibration_runs.parquet) under goods_data_dir.\n"
        "  --budget-seconds: calibration wall budget (default from calibration_config in YAML or 1200s).\n"
        "  --calibration-pool-size: tag pool size for calibration (default from YAML or 30).\n"
        "  --ignore-stale-calibration: use calibration.yaml even if fingerprint mismatches live config.\n"
        "  --reset-data: delete all *.parquet in goods_data_dir once at start.\n"
        "  --verbose: print full JSON for each round (default mode only; very noisy).\n"
        "  --config: evaluator YAML (default: ./config.yaml or GOODS_LABELER_CONFIG).\n"
        "  create-good: copy GoodsEvaluator/<template>/ to GoodsEvaluator/<NEW_GOOD>/; "
        "see create-good --help.",
        file=sys.stderr,
    )


def _parse_argv(
    argv: list[str],
) -> tuple[
    Path | None,
    bool | None,
    bool,
    bool,
    bool,
    float | None,
    int | None,
    bool,
    list[str],
]:
    reset_cli: bool | None = None
    stability = False
    calibrate = False
    verbose = False
    ignore_stale = False
    budget_seconds: float | None = None
    pool_size: int | None = None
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
        elif a in _CALIBRATE_FLAGS:
            calibrate = True
        elif a in _IGNORE_STALE_FLAGS:
            ignore_stale = True
        elif a in ("--budget-seconds", "--budget_seconds"):
            if i + 1 >= len(argv):
                return (
                    None,
                    None,
                    False,
                    False,
                    False,
                    None,
                    None,
                    False,
                    ["missing value for --budget-seconds"],
                )
            budget_seconds = float(argv[i + 1])
            i += 1
        elif a in ("--calibration-pool-size", "--calibration_pool_size"):
            if i + 1 >= len(argv):
                return (
                    None,
                    None,
                    False,
                    False,
                    False,
                    None,
                    None,
                    False,
                    ["missing value for --calibration-pool-size"],
                )
            pool_size = int(argv[i + 1])
            i += 1
        elif a in ("--config", "-c"):
            if i + 1 >= len(argv):
                return (
                    None,
                    None,
                    False,
                    False,
                    False,
                    None,
                    None,
                    False,
                    ["missing value for --config"],
                )
            config_path = Path(argv[i + 1])
            i += 1
        else:
            return (
                None,
                None,
                False,
                False,
                False,
                None,
                None,
                False,
                [a],
            )
        i += 1
    return (
        config_path,
        reset_cli,
        stability,
        verbose,
        calibrate,
        budget_seconds,
        pool_size,
        ignore_stale,
        [],
    )


def main() -> int:
    argv = [a for a in sys.argv[1:] if a]
    if argv and argv[0] == "create-good":
        try:
            return run_create_good(argv[1:])
        except SystemExit as e:
            code = e.code
            if code is None:
                return 0
            return int(code) if isinstance(code, int) else 1
    if any(x in ("-h", "--help") for x in argv):
        _usage()
        return 0
    (
        config_path,
        reset_cli,
        stability,
        verbose,
        calibrate,
        budget_seconds,
        pool_size,
        ignore_stale,
        rest,
    ) = _parse_argv(argv)
    if rest:
        _usage()
        return 2
    try:
        cfg = resolve_config_yaml(explicit=config_path)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 1

    if stability and calibrate:
        print("Cannot combine --stability with --calibrate.", file=sys.stderr)
        return 2

    if calibrate:
        paths = load_labeling_config(cfg)
        do_reset = paths.reset_data if reset_cli is None else reset_cli
        if do_reset:
            clear_goods_data_parquets(paths.goods_data_dir)
        sched = load_calibration_scheduler_config(cfg)
        bud = float(sched.budget_seconds if budget_seconds is None else budget_seconds)
        pool = pool_size if pool_size is not None else sched.pool_size
        run_calibration(
            cfg,
            budget_seconds=max(30.0, bud),
            pool_size=pool,
            grid=sched.grid,
            alpha=sched.alpha,
            verbose=True,
        )
        return 0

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

    run_labeling_session(
        cfg,
        reset_data_override=reset_cli,
        verbose=verbose,
        ignore_stale_calibration=ignore_stale,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
