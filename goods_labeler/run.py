"""Run one OpenSkill + LLM goods-labeling request; shared execution for production vs stability tests."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Any

from feature_generation.config import FeatureGeneratorConfig

from openskill.models import PlackettLuce

from llm_client import LlmHttpError, complete_chat_with_metadata
from llm_client.config import LabelingModelConfig

from .config import (
    LabelingPaths,
    feature_and_llm_config,
    load_calibration_scheduler_config,
    load_labeling_config,
    load_testing_stability_config,
)
from .console_stats import (
    count_parse_ok_runs,
    format_openskill_distribution_metrics,
    format_openskill_leaderboard,
    format_openskill_progress_line,
    openskill_progress_metrics,
    ratings_from_production_runs,
)
from .openskill_state import apply_n_way_ranking, rebuild_ratings_from_runs
from .parse import parse_ranking_json, ranking_to_tag_order
from .prepared import PreparedLabelingRequest, prepare_labeling_request
from .printout import print_result_row
from .persist import (
    append_label_rows,
    append_run,
    clear_goods_data_parquets,
    load_runs,
    next_round_index,
    utcnow,
)
from . import session_context as _session_ctx
from .calibration import CalibrationResult


def execute_labeling_request(
    llm_cfg: LabelingModelConfig,
    prepared: PreparedLabelingRequest,
    *,
    runs_path: Path,
    update_openskill: bool,
    labels_path: Path | None = None,
    extra_row_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    One HTTP completion + optional OpenSkill N-way update + append to *runs_path*.

    ``llm_attempts`` applies to **both** transport failures (:exc:`LlmHttpError`) and
    JSON/parse failures: after a successful HTTP response, if the ranking cannot be
    parsed, the client sleeps ``llm_retry_backoff`` and requests a **new** completion
    until attempts are exhausted.

    *extra_row_fields* is merged into the row (e.g. ``stability_trial``, ``run_mode``).
    """
    runs = load_runs(runs_path)
    ridx = next_round_index(runs)
    n = prepared.n
    shuf = prepared.shuff_tags
    hashes = prepared.shuffled_input_hashes

    raw = ""
    rsn: str | None = None
    t_used = 0.0
    last_err: str | None = None
    tag_order: list[str] | None = None
    parse_ok = False

    for attempt in range(llm_cfg.llm_attempts):
        try:
            r = complete_chat_with_metadata(
                llm_cfg,
                prepared.messages,
                timeout_s=600.0,
            )
            raw = r.content
            rsn = r.reasoning
            t_used = r.response_time_s
        except LlmHttpError as e:
            last_err = str(e)
            if attempt + 1 < llm_cfg.llm_attempts:
                time.sleep(llm_cfg.llm_retry_backoff * (1 + attempt * 0.1))
            continue

        perm, perr = parse_ranking_json(raw)
        tag_order = ranking_to_tag_order(perm, n, shuf) if perm is not None else None
        if tag_order is not None:
            parse_ok = True
            break

        last_err = perr or "invalid_permutation"
        if attempt + 1 < llm_cfg.llm_attempts:
            time.sleep(llm_cfg.llm_retry_backoff * (1 + attempt * 0.1))

    if not parse_ok:
        perr_out = last_err or "parse_failed"
        row: dict[str, Any] = {
            "ts_utc": utcnow(),
            "round_index": ridx,
            "hash_seed": prepared.hash_seed,
            "shuffled_input_hashes": hashes,
            "shuffled_location_tags": shuf,
            "model_ranking_tags": [],
            "parse_ok": False,
            "parse_error": perr_out,
            "response_time_s": t_used,
            "reasoning": rsn,
            "model_name": llm_cfg.model_name,
            "raw_assistant": raw,
        }
        if extra_row_fields:
            row = {**row, **extra_row_fields}
        append_run(runs_path, row)
        return row

    if update_openskill and tag_order:
        model = PlackettLuce()
        ratings = rebuild_ratings_from_runs(
            model,
            runs,
            all_tags=list(prepared.all_tags),
            normalize_ranking_tags=prepared.feature_canonical_maps.normalize_ranking_tags,
        )
        apply_n_way_ranking(model, ratings, tag_order)
    row = {
        "ts_utc": utcnow(),
        "round_index": ridx,
        "hash_seed": prepared.hash_seed,
        "shuffled_input_hashes": hashes,
        "shuffled_location_tags": shuf,
        "model_ranking_tags": list(tag_order),
        "parse_ok": True,
        "parse_error": None,
        "response_time_s": t_used,
        "reasoning": rsn,
        "model_name": llm_cfg.model_name,
        "raw_assistant": raw,
    }
    if extra_row_fields:
        row = {**row, **extra_row_fields}
    append_run(runs_path, row)
    if labels_path is not None and parse_ok and tag_order:
        append_label_rows(
            labels_path,
            ts_utc=row["ts_utc"],
            round_index=ridx,
            tag_order_best_first=tag_order,
            tag_feature_hash=prepared.picked_tag_feature_hash,
            prompt_sha256=prepared.prompt_sha256,
            model_name=llm_cfg.model_name,
            extra=extra_row_fields,
        )
    return row


def run_for_default_config(
    config_yaml: Path | str,
    *,
    rng: random.Random | None = None,
    reset_data_override: bool | None = None,
    ignore_stale_calibration: bool = False,
) -> dict[str, Any]:
    """
    One production round: same as :func:`run_labeling_once` after optional data reset.

    Stability / variance tests use :func:`run_base_stability` (e.g. CLI ``--stability``).

    If *reset_data_override* is true, clears goods-data parquets before running (ignores YAML).
    If false, never clears from this flag. If None, uses ``LabelingPaths.reset_data``.
    """
    yp = Path(config_yaml)
    paths = load_labeling_config(yp)
    do_reset = paths.reset_data if reset_data_override is None else reset_data_override
    if do_reset:
        clear_goods_data_parquets(paths.goods_data_dir)
    return run_labeling_once(
        yp,
        rng=rng,
        _paths=paths,
        ignore_stale_calibration=ignore_stale_calibration,
    )


def run_labeling_round(
    config_yaml: Path | str,
    *,
    rng: random.Random | None = None,
    _paths: LabelingPaths | None = None,
    ignore_stale_calibration: bool = False,
) -> tuple[dict[str, Any], PreparedLabelingRequest, dict[str, float]]:
    """
    One production round with timing splits: prepare wall, execute wall, total wall.

    *execute* wall includes HTTP, parse, parquet append (not OpenSkill prep in :func:`prepare_labeling_request`).
    """
    yp = Path(config_yaml)
    paths = _paths if _paths is not None else load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    rng = rng or random.Random()
    if not _session_ctx.is_calibration_session_configured():
        fatal, warn = _setup_calibration_session(
            yp, paths, fcfg, llm_cfg, ignore_stale=ignore_stale_calibration
        )
        if fatal:
            raise RuntimeError(fatal)
        if warn:
            print(warn)
    t0 = time.perf_counter()
    prepared = prepare_labeling_request(yp, fcfg, llm_cfg, paths, rng=rng)
    t_prep = time.perf_counter() - t0
    t1 = time.perf_counter()
    row = execute_labeling_request(
        llm_cfg,
        prepared,
        runs_path=paths.runs_parquet,
        update_openskill=True,
        labels_path=paths.results_parquet,
    )
    t_exec = time.perf_counter() - t1
    t_total = time.perf_counter() - t0
    timing = {
        "prepare_s": t_prep,
        "execute_wall_s": t_exec,
        "round_wall_s": t_total,
    }
    return row, prepared, timing


_SNAPSHOT_EVERY = 10  # rounds between full leaderboard + distribution prints
_TREND_WINDOWS = (10, 25)  # look-back windows (rounds) for sigma-reduction trend on exit


def _tags_from_pair_matchup_count(m: int) -> int:
    """Solve ``n*(n-1)/2 = m`` for positive *n* (full OpenSkill pool size)."""
    if m <= 0:
        return 0
    disc = 1 + 8 * m
    return int((1.0 + disc**0.5) / 2.0)


def ensure_production_calibration_loaded(
    config_yaml: Path | str,
    *,
    ignore_stale_calibration: bool = False,
) -> None:
    """
    Load ``calibration.yaml`` into :mod:`goods_labeler.session_context` if not already configured.

    Used by :func:`preview_prompt` so previews match production prompt-size selection.
    Raises :exc:`RuntimeError` on fatal fingerprint mismatch (same as production session).
    """
    if _session_ctx.is_calibration_session_configured():
        return
    yp = Path(config_yaml)
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    fatal, warn = _setup_calibration_session(
        yp, paths, fcfg, llm_cfg, ignore_stale=ignore_stale_calibration
    )
    if fatal:
        raise RuntimeError(fatal)
    if warn:
        print(warn)


def _setup_calibration_session(
    yp: Path,
    paths: LabelingPaths,
    fcfg: FeatureGeneratorConfig,
    llm_cfg: LabelingModelConfig,
    *,
    ignore_stale: bool,
) -> tuple[str | None, str | None]:
    """
    Validate ``calibration.yaml`` and configure :mod:`goods_labeler.session_context`.

    Returns ``(fatal_error_message, warn_message)``.
    """
    from .calibration import validate_production_calibration

    res, use_cal, msg = validate_production_calibration(
        yp, paths, fcfg, llm_cfg, ignore_stale=ignore_stale
    )
    if msg is not None and res is None and not use_cal:
        return msg, None
    warn = (
        f"[session] ignoring stale calibration.yaml fingerprint ({msg})"
        if (msg is not None and use_cal and res is not None)
        else None
    )
    _session_ctx.configure_production_calibration(res, use_calibrated=use_cal)
    return None, warn


def _print_calibration_session_header(paths: LabelingPaths, cal: CalibrationResult) -> None:
    full_n = _tags_from_pair_matchup_count(int(cal.full_1v1_matchups))
    age_h = 0.0
    if paths.calibration_yaml.is_file():
        age_h = (time.time() - paths.calibration_yaml.stat().st_mtime) / 3600.0
    parts_ir: list[str] = []
    for nv in sorted(cal.per_n):
        st = cal.per_n[nv]
        parts_ir.append(f"N={nv}:{st.info_rate:.3f}")
    ir_line = "  ".join(parts_ir) if parts_ir else "(no per-N data)"
    eta = cal.eta_full_1v1_at_recommended_hours
    eta_txt = f"{eta:.1f}h" if eta is not None else "n/a"
    print(
        f"[session] calibration: age={age_h:.2f}h  n2_baseline={cal.n2_self_consistency:.3f}  "
        f"recommended_static_N={cal.recommended_n_static}  "
        f"full_tag_pool={full_n}  full_1v1_matchups={cal.full_1v1_matchups}"
    )
    print(f"[session] expected pair yield/s (static curve):  {ir_line}")
    print(
        f"[session] ETA full 1v1 coverage @ recommended N (heuristic): ~{eta_txt} wall "
        f"(uses measured info_rate; sampler differs from full round-robin)"
    )


def _print_full_snapshot(ratings: dict[str, Any], runs_df: Any, trade_good: str) -> None:
    n_ok, n_all = count_parse_ok_runs(runs_df)
    print(f"  runs logged: {n_all} total, {n_ok} parse_ok")
    print(format_openskill_leaderboard(ratings, trade_good=trade_good, top_n=10, bottom_m=5))
    print(format_openskill_distribution_metrics(ratings))


def run_labeling_session(
    config_yaml: Path | str,
    *,
    rng: random.Random | None = None,
    reset_data_override: bool | None = None,
    verbose: bool = False,
    ignore_stale_calibration: bool = False,
) -> None:
    """
    Continuous production labeling until Ctrl+C. Appends to Parquet each round; safe to resume.

    If ``calibration.yaml`` is missing, unreadable, or its **fingerprint** no longer matches
    the evaluator (model, prompt, ``location_features``, or N bounds), runs a calibration
    sweep first using ``calibration_config`` from the evaluator YAML (same defaults as
    ``python -m goods_labeler --calibrate``), then continues in the calibrated scheduler mode.
    Pass ``--ignore-stale-calibration`` to keep an old artifact without re-running calibration.

    Per-round output is one timing line + one progress line (coverage, sigma-median,
    phase, top tag). A full leaderboard + distribution snapshot prints every
    ``_SNAPSHOT_EVERY`` rounds and once on exit. The exit summary also reports how much
    ``sigma_reduction_pct`` improved over the last 10 and 25 rounds so you can see whether
    the run is still learning.
    """
    yp = Path(config_yaml)
    paths = load_labeling_config(yp)
    do_reset = paths.reset_data if reset_data_override is None else reset_data_override
    if do_reset:
        n_del = clear_goods_data_parquets(paths.goods_data_dir)
        print(f"[session] reset_data: removed {n_del} parquet file(s) under {paths.goods_data_dir}")

    fcfg, llm_cfg = feature_and_llm_config(yp)
    rng = rng or random.Random()
    _session_ctx.clear_production_calibration()
    fatal, warn = _setup_calibration_session(
        yp, paths, fcfg, llm_cfg, ignore_stale=ignore_stale_calibration
    )

    def _rerun_calibration_and_reload() -> bool:
        nonlocal fatal, warn
        from .calibration import run_calibration

        sched = load_calibration_scheduler_config(yp)
        run_calibration(
            yp,
            budget_seconds=float(sched.budget_seconds),
            pool_size=sched.pool_size,
            grid=sched.grid,
            alpha=sched.alpha,
            verbose=True,
        )
        _session_ctx.clear_production_calibration()
        fatal, warn = _setup_calibration_session(
            yp, paths, fcfg, llm_cfg, ignore_stale=ignore_stale_calibration
        )
        if fatal:
            print(f"[session] ERROR: {fatal}", file=sys.stderr)
            print(
                "[session] After calibration sweep, setup still failed. Try "
                "`--ignore-stale-calibration` or inspect goods_data_dir/calibration.yaml.",
                file=sys.stderr,
            )
            return False
        return True

    if fatal:
        print(
            f"[session] {fatal}\n"
            "[session] Re-running calibration sweep using `calibration_config` from the "
            "evaluator YAML, then continuing with production labeling.",
            flush=True,
        )
        if not _rerun_calibration_and_reload():
            return
    elif not _session_ctx.get_production_calibration()[1]:
        print(
            "[session] No calibration.yaml under goods_data_dir; running a calibration sweep "
            "using `calibration_config` from the evaluator YAML (same defaults as --calibrate), "
            "then continuing with production labeling.",
            flush=True,
        )
        if not _rerun_calibration_and_reload():
            return

    if warn:
        print(warn)

    cal, use_cal = _session_ctx.get_production_calibration()
    if use_cal and cal is not None:
        _print_calibration_session_header(paths, cal)
    else:
        print(
            "[session] no calibration.yaml or not using calibrated scheduler: "
            "legacy adaptive_n (upset-rate). For calibrated scheduling run: "
            "python -m goods_labeler --config ... --calibrate"
        )

    session_t0 = time.perf_counter()
    rounds_done = 0
    sum_llm_s = 0.0
    sum_round_wall = 0.0
    sigma_reduction_history: list[float] = []
    n_chosen_history: list[int] = []
    struggle_history: list[float] = []
    mode_counts: dict[str, int] = {}
    interrupted = False
    tg = paths.trade_good

    print(
        f"[session] production labeling -> {paths.runs_parquet}\n"
        f"          trade_good={tg!r}  "
        f"candidates_per_prompt initial={llm_cfg.candidates_per_prompt} "
        f"min={llm_cfg.candidates_per_prompt_min} max={llm_cfg.candidates_per_prompt_max}  "
        f"adaptive_history={llm_cfg.adaptive_history_rounds}  "
        f"window_size={paths.openskill_window_size}  "
        f"snapshot_every={_SNAPSHOT_EVERY}\n"
        f"          Ctrl+C to stop; resume without --reset-data."
    )

    try:
        while True:
            row, prepared, timing = run_labeling_round(
                yp,
                rng=rng,
                _paths=paths,
                ignore_stale_calibration=ignore_stale_calibration,
            )
            rounds_done += 1
            ridx = row.get("round_index")
            llm_s = float(row.get("response_time_s") or 0.0)
            sum_llm_s += llm_s
            sum_round_wall += timing["round_wall_s"]
            ok = bool(row.get("parse_ok"))

            runs_df = load_runs(paths.runs_parquet)
            ratings = ratings_from_production_runs(
                runs_df,
                prepared.all_tags,
                normalize_ranking_tags=prepared.feature_canonical_maps.normalize_ranking_tags,
            )
            allowed = set(prepared.all_tags)
            ratings = {t: r for t, r in ratings.items() if t in allowed}
            prog = openskill_progress_metrics(ratings)
            sigma_reduction_history.append(float(prog["sigma_reduction_pct"]))
            adapt = prepared.adaptive_n_debug
            n_chosen_history.append(int(prepared.n))
            mode_counts[str(adapt.get("mode", "?"))] = (
                mode_counts.get(str(adapt.get("mode", "?")), 0) + 1
            )
            if adapt.get("struggle") is not None:
                struggle_history.append(float(adapt["struggle"]))
            elif adapt.get("best_score") is not None:
                struggle_history.append(float(adapt["best_score"]))
            mode = adapt.get("mode", "?")
            struggle_txt = ""
            if mode == "calibrated":
                bits: list[str] = []
                if adapt.get("best_score") is not None:
                    bits.append(f"score={float(adapt['best_score']):.3f}")
                if adapt.get("fidelity_k") is not None:
                    bits.append(f"fid={float(adapt['fidelity_k']):.3f}")
                if adapt.get("contention_k") is not None:
                    bits.append(f"cont={float(adapt['contention_k']):.3f}")
                struggle_txt = ", " + ", ".join(bits) if bits else ""
            elif adapt.get("struggle") is not None:
                struggle_txt = f", struggle={float(adapt['struggle']):.2f}"

            print(
                f"[round {ridx}] {'ok' if ok else 'FAIL'}  "
                f"round={timing['round_wall_s']:.2f}s  llm={llm_s:.2f}s  "
                f"prep={timing['prepare_s']:.2f}s  "
                f"n={prepared.n}({mode}{struggle_txt})"
            )
            print(format_openskill_progress_line(ratings))
            if verbose:
                print_result_row(row)
            if rounds_done % _SNAPSHOT_EVERY == 0:
                print()
                _print_full_snapshot(ratings, runs_df, tg)
            print()
    except KeyboardInterrupt:
        interrupted = True
        print("\n[session] interrupted (KeyboardInterrupt)")
    finally:
        total_s = time.perf_counter() - session_t0
        avg_llm = sum_llm_s / rounds_done if rounds_done else 0.0
        avg_round = sum_round_wall / rounds_done if rounds_done else 0.0
        print(
            f"[session] done  rounds={rounds_done}  total_wall={total_s:.2f}s  "
            f"avg_round_wall={avg_round:.2f}s  sum_llm_reported={sum_llm_s:.2f}s  "
            f"avg_llm_reported={avg_llm:.2f}s"
        )
        if sigma_reduction_history:
            current = sigma_reduction_history[-1]
            trend_bits: list[str] = [f"sigma_reduction={current:.2f}%"]
            for w in _TREND_WINDOWS:
                if len(sigma_reduction_history) > w:
                    delta = current - sigma_reduction_history[-w - 1]
                    trend_bits.append(f"delta_last_{w}r=+{delta:.2f}%")
            print("[session] learning trend  " + "  ".join(trend_bits))
        if n_chosen_history:
            avg_n = sum(n_chosen_history) / len(n_chosen_history)
            recent = n_chosen_history[-min(25, len(n_chosen_history)) :]
            avg_n_recent = sum(recent) / len(recent)
            parts = [f"avg_n={avg_n:.2f}", f"avg_n_last25r={avg_n_recent:.2f}"]
            if struggle_history:
                recent_s = struggle_history[-min(25, len(struggle_history)) :]
                parts.append(f"avg_signal={sum(recent_s) / len(recent_s):.3f}")
            mode_summary = ",".join(
                f"{m}={mode_counts[m]}"
                for m in sorted(mode_counts, key=lambda x: -mode_counts[x])
            )
            parts.append(f"modes=[{mode_summary}]")
            print("[session] adaptive_n  " + "  ".join(parts))
        if rounds_done > 0 and not verbose:
            try:
                runs_df = load_runs(paths.runs_parquet)
                ratings_final = ratings_from_production_runs(
                    runs_df,
                    prepared.all_tags,
                    normalize_ranking_tags=prepared.feature_canonical_maps.normalize_ranking_tags,
                )
                allowed = set(prepared.all_tags)
                ratings_final = {t: r for t, r in ratings_final.items() if t in allowed}
                print()
                _print_full_snapshot(ratings_final, runs_df, tg)
            except Exception as e:  # noqa: BLE001
                print(f"[session] final snapshot skipped ({type(e).__name__}: {e})")
        if interrupted:
            print("[session] data on disk is up to date for the last completed round.")


def run_labeling_once(
    config_yaml: Path | str,
    *,
    rng: random.Random | None = None,
    _paths: LabelingPaths | None = None,
    ignore_stale_calibration: bool = False,
) -> dict[str, Any]:
    """
    One production LLM call: OpenSkill, shuffle, log to runs Parquet,
    update Plackett–Luce (via the logged row; see :func:`rebuild_ratings_from_runs`).
    """
    yp = Path(config_yaml)
    paths = _paths if _paths is not None else load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    rng = rng or random.Random()
    fatal, warn = _setup_calibration_session(
        yp, paths, fcfg, llm_cfg, ignore_stale=ignore_stale_calibration
    )
    if fatal:
        raise RuntimeError(fatal)
    if warn:
        print(warn)
    prepared = prepare_labeling_request(
        yp, fcfg, llm_cfg, paths, rng=rng
    )
    return execute_labeling_request(
        llm_cfg,
        prepared,
        runs_path=paths.runs_parquet,
        update_openskill=True,
        labels_path=paths.results_parquet,
    )


def run_base_stability(
    config_yaml: Path | str,
    *,
    _paths: LabelingPaths | None = None,
) -> list[dict[str, Any]]:
    """
    *Base stability*: one fixed OpenSkill + shuffle, then
    ``testing_config.identical_prompt_repeats`` independent LLM calls with the **same** messages.
    No OpenSkill file updates; appends to ``testing_config.result_filename`` under *goods_data_dir*.

    Require ``load_testing_stability_config`` to be non-None; otherwise raises ``ValueError``.
    """
    yp = Path(config_yaml)
    st = load_testing_stability_config(yp)
    if st is None:
        raise ValueError(
            f"{yp}: set testing_config.identical_prompt_repeats (or `runs`) to a positive int"
        )
    paths = _paths if _paths is not None else load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    rng = (
        random.Random(st.fixed_prompt_seed)
        if st.fixed_prompt_seed is not None
        else random.Random()
    )
    prepared = prepare_labeling_request(yp, fcfg, llm_cfg, paths, rng=rng)
    out_path = paths.stability_runs_path(st.result_filename)
    rows: list[dict[str, Any]] = []
    for trial in range(st.identical_prompt_repeats):
        row = execute_labeling_request(
            llm_cfg,
            prepared,
            runs_path=out_path,
            update_openskill=False,
            labels_path=paths.results_parquet,
            extra_row_fields={
                "run_mode": "stability_base",
                "stability_trial": trial,
                "prompt_sha256": prepared.prompt_sha256,
            },
        )
        rows.append(row)
    return rows
