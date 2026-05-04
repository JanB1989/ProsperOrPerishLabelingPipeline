"""Calibration sweep (latency + fidelity vs N=2 anchor) and ``calibration.yaml`` artifact."""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from openskill.models import PlackettLuce

from feature_generation.baseline_parquet import add_feature_hash_to_locations
from feature_generation.config import FeatureGeneratorConfig
from llm_client.config import LabelingModelConfig

from .canonical_features import feature_canonical_maps_from_frame
from .config import (
    DEFAULT_CALIBRATION_BUDGET_SECONDS,
    DEFAULT_CALIBRATION_GRID,
    DEFAULT_CALIBRATION_POOL_SIZE,
    LabelingPaths,
    feature_and_llm_config,
    load_labeling_config,
)
from .openskill_state import (
    build_seen_set_from_runs,
    pick_n_unique_tags,
    pair_suggestions,
    rebuild_ratings_from_runs,
)
from .persist import load_runs

MIN_N2_VOTES_FOR_ANCHOR = 2
"""Unordered pair needs at least this many N=2 parseable trials to define an anchor winner."""


@dataclass(frozen=True)
class CalibrationFingerprint:
    model_name: str
    temperature: float
    thinking_mode: bool
    max_tokens: int
    feature_hash_seed: int
    location_features_sha256: str
    prompt_module_sha256: str
    n_min: int
    n_max: int

    def to_mapping(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "thinking_mode": self.thinking_mode,
            "max_tokens": self.max_tokens,
            "feature_hash_seed": self.feature_hash_seed,
            "location_features_sha256": self.location_features_sha256,
            "prompt_module_sha256": self.prompt_module_sha256,
            "n_min": self.n_min,
            "n_max": self.n_max,
        }

    @staticmethod
    def from_mapping(m: dict[str, Any]) -> CalibrationFingerprint:
        return CalibrationFingerprint(
            model_name=str(m.get("model_name", "")),
            temperature=float(m.get("temperature", 0.0)),
            thinking_mode=bool(m.get("thinking_mode", False)),
            max_tokens=int(m.get("max_tokens", 0)),
            feature_hash_seed=int(m.get("feature_hash_seed", 0)),
            location_features_sha256=str(m.get("location_features_sha256", "")),
            prompt_module_sha256=str(m.get("prompt_module_sha256", "")),
            n_min=int(m.get("n_min", 2)),
            n_max=int(m.get("n_max", 2)),
        )


@dataclass
class PerNCalibrationStats:
    n: int
    calls: int
    latency_mean: float
    latency_p50: float
    latency_p90: float
    fidelity: float
    fidelity_se: float
    pairs_per_call: int
    info_rate: float


@dataclass
class CalibrationResult:
    """In-memory calibration curve + metadata (from YAML or fresh aggregation)."""

    schema_version: int
    trade_good: str
    created_utc: str
    budget_seconds: float
    alpha: float
    fingerprint: CalibrationFingerprint
    pool_size: int
    full_1v1_matchups: int
    n2_self_consistency: float
    per_n: dict[int, PerNCalibrationStats]
    recommended_n_static: int
    eta_full_1v1_at_recommended_hours: float | None
    raw_yaml_path: Path | None = None

    def fidelity_for_n(self, n: int) -> float:
        if n in self.per_n:
            return self.per_n[n].fidelity
        keys = sorted(self.per_n)
        if not keys:
            return 0.5
        if n <= keys[0]:
            return self.per_n[keys[0]].fidelity
        if n >= keys[-1]:
            return self.per_n[keys[-1]].fidelity
        lo = max(k for k in keys if k <= n)
        hi = min(k for k in keys if k >= n)
        if lo == hi:
            return self.per_n[lo].fidelity
        fl, fh = self.per_n[lo].fidelity, self.per_n[hi].fidelity
        t = (n - lo) / (hi - lo) if hi != lo else 0.0
        return fl + t * (fh - fl)

    def latency_mean_for_n(self, n: int) -> float:
        if n in self.per_n:
            return max(self.per_n[n].latency_mean, 0.5)
        keys = sorted(self.per_n)
        if not keys:
            return 10.0
        if n <= keys[0]:
            return max(self.per_n[keys[0]].latency_mean, 0.5)
        if n >= keys[-1]:
            return max(self.per_n[keys[-1]].latency_mean, 0.5)
        lo = max(k for k in keys if k <= n)
        hi = min(k for k in keys if k >= n)
        if lo == hi:
            return max(self.per_n[lo].latency_mean, 0.5)
        ll, lh = self.per_n[lo].latency_mean, self.per_n[hi].latency_mean
        t = (n - lo) / (hi - lo) if hi != lo else 0.0
        return max(ll + t * (lh - ll), 0.5)

    def info_rate_static(self, n: int) -> float:
        p = n * (n - 1) // 2
        f = max(1e-6, min(1.0, self.fidelity_for_n(n)))
        lat = self.latency_mean_for_n(n)
        return p * (f**self.alpha) / lat


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compute_live_fingerprint(
    config_yaml: Path,
    fcfg: FeatureGeneratorConfig,
    llm_cfg: LabelingModelConfig,
    paths: LabelingPaths,
    *,
    n_min: int,
    n_max: int,
) -> CalibrationFingerprint:
    raw = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{config_yaml}: invalid YAML")
    lf = raw.get("location_features") or raw.get("locationFeatures")
    lf_canon = json.dumps(lf, sort_keys=True, default=str)
    loc_sha = _sha256_text(f"{fcfg.hash_seed}\n{lf_canon}")
    prompt_path = paths.config_dir / "prompt.py"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"prompt.py missing: {prompt_path}")
    prompt_sha = _sha256_file(prompt_path)
    return CalibrationFingerprint(
        model_name=llm_cfg.model_name,
        temperature=llm_cfg.temperature,
        thinking_mode=llm_cfg.thinking_mode,
        max_tokens=llm_cfg.max_tokens,
        feature_hash_seed=fcfg.hash_seed,
        location_features_sha256=loc_sha,
        prompt_module_sha256=prompt_sha,
        n_min=n_min,
        n_max=n_max,
    )


def fingerprint_matches(
    stored: CalibrationFingerprint | None,
    live: CalibrationFingerprint,
) -> tuple[bool, str | None]:
    if stored is None:
        return False, "no stored fingerprint"
    s, l = stored, live
    checks: list[tuple[str, Any, Any]] = [
        ("model_name", s.model_name, l.model_name),
        ("temperature", s.temperature, l.temperature),
        ("thinking_mode", s.thinking_mode, l.thinking_mode),
        ("max_tokens", s.max_tokens, l.max_tokens),
        ("feature_hash_seed", s.feature_hash_seed, l.feature_hash_seed),
        ("location_features_sha256", s.location_features_sha256, l.location_features_sha256),
        ("prompt_module_sha256", s.prompt_module_sha256, l.prompt_module_sha256),
        ("n_min", s.n_min, l.n_min),
        ("n_max", s.n_max, l.n_max),
    ]
    for name, a, b in checks:
        if a != b:
            return False, f"fingerprint mismatch: {name} {a!r} != {b!r}"
    return True, None


def _load_df_and_maps(
    config_yaml: Path,
    fcfg: FeatureGeneratorConfig,
    paths: LabelingPaths,
) -> tuple[pl.DataFrame, Any, tuple[str, ...], dict[str, int]]:
    bp = paths.baseline_parquet
    if not bp.is_file():
        raise FileNotFoundError(f"baseline_parquet not found: {bp}")
    need_cols = list(
        dict.fromkeys(
            [
                "location_tag",
                *fcfg.source_columns,
                *fcfg.dealbreaker_columns,
                *fcfg.raw_good_protection_read_columns,
            ]
        )
    )
    df0 = pl.read_parquet(bp, columns=need_cols)
    missing = [c for c in need_cols if c not in df0.columns]
    if missing:
        raise ValueError(f"{bp}: missing columns {missing}; have {df0.columns}")
    df = add_feature_hash_to_locations(
        df0,
        config_yaml,
        hash_column="feature_hash",
        exclude_dealbreakers=True,
    )
    fc = feature_canonical_maps_from_frame(df)
    all_tags = tuple(fc.canonical_tags)
    tmap = fc.canonical_tag_to_hash
    return df, fc, all_tags, tmap


def pick_calibration_pool(
    config_yaml: Path,
    fcfg: FeatureGeneratorConfig,
    paths: LabelingPaths,
    *,
    pool_size: int,
    rng: random.Random,
) -> list[str]:
    df, fc, all_tags, _tmap = _load_df_and_maps(config_yaml, fcfg, paths)
    n_pool = min(pool_size, len(all_tags))
    if n_pool < 2:
        raise ValueError("calibration pool needs at least 2 tags")
    runs = load_runs(paths.runs_parquet)
    norm = fc.normalize_ranking_tags
    model = PlackettLuce()
    tags_list = list(all_tags)
    ratings = rebuild_ratings_from_runs(
        model, runs, all_tags=tags_list, normalize_ranking_tags=norm
    )
    allowed = set(all_tags)
    ratings = {t: r for t, r in ratings.items() if t in allowed}
    seen = {
        k
        for k in build_seen_set_from_runs(runs, normalize_ranking_tags=norm)
        if k[0] in allowed and k[1] in allowed
    }
    m_sorted = sorted(tags_list, key=lambda t: (ratings[t].mu, t))
    sug = pair_suggestions(
        model, ratings, seen, window_size=paths.openskill_window_size
    )
    picked = pick_n_unique_tags(sug, n_pool, ordered_fallback=m_sorted)
    if len(picked) >= n_pool:
        return picked[:n_pool]
    rest = [t for t in m_sorted if t not in set(picked)]
    rng.shuffle(rest)
    for t in rest:
        if t not in picked:
            picked.append(t)
        if len(picked) >= n_pool:
            break
    return picked[:n_pool]


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    w = k - lo
    return xs[lo] * (1 - w) + xs[hi] * w


def aggregate_calibration_runs(
    runs_df: pl.DataFrame,
    *,
    alpha: float,
    pool_size: int,
    full_pool_tags: int,
    trade_good: str,
    budget_seconds: float,
    fingerprint: CalibrationFingerprint,
) -> CalibrationResult:
    """Build :class:`CalibrationResult` from calibration Parquet rows."""
    if runs_df.is_empty() or "run_mode" not in runs_df.columns:
        return _empty_result(
            fingerprint=fingerprint,
            trade_good=trade_good,
            budget_seconds=budget_seconds,
            alpha=alpha,
            pool_size=pool_size,
            full_pool_tags=full_pool_tags,
        )
    r = runs_df.filter(pl.col("run_mode") == "calibration")
    if "parse_ok" in r.columns:
        r = r.filter(pl.col("parse_ok") == True)  # noqa: E712
    if r.is_empty():
        return _empty_result(
            fingerprint=fingerprint,
            trade_good=trade_good,
            budget_seconds=budget_seconds,
            alpha=alpha,
            pool_size=pool_size,
            full_pool_tags=full_pool_tags,
        )

    n2_rows: list[list[str]] = []
    by_n: dict[int, list[dict[str, Any]]] = {}
    for row in r.iter_rows(named=True):
        raw = row.get("model_ranking_tags")
        if not raw:
            continue
        tags = [str(x) for x in raw]
        cn = row.get("calibration_n")
        if cn is None:
            continue
        n_val = int(cn)
        if n_val == 2 and len(tags) == 2:
            n2_rows.append(tags)
        by_n.setdefault(n_val, []).append(row)

    # Anchor: per unordered pair (a,b) with a<b lex, count wins for each tag.
    wins_a: dict[tuple[str, str], dict[str, int]] = {}
    for tags in n2_rows:
        best, worst = tags[0], tags[1]
        a, b = sorted((best, worst))
        key = (a, b)
        d = wins_a.setdefault(key, {})
        d[best] = d.get(best, 0) + 1

    def anchor_winner(t1: str, t2: str) -> str | None:
        a, b = sorted((t1, t2))
        key = (a, b)
        if key not in wins_a:
            return None
        c = wins_a[key]
        tot = sum(c.values())
        if tot < MIN_N2_VOTES_FOR_ANCHOR:
            return None
        wa, wb = c.get(a, 0), c.get(b, 0)
        if wa > wb:
            return a
        if wb > wa:
            return b
        return None

    # N=2 self-consistency: among pairs with enough votes, does each trial's winner match majority?
    n2_ok = 0
    n2_den = 0
    for tags in n2_rows:
        best, _worst = tags[0], tags[1]
        a, b = sorted((tags[0], tags[1]))
        key = (a, b)
        c_all = wins_a.get(key)
        if not c_all or sum(c_all.values()) < MIN_N2_VOTES_FOR_ANCHOR:
            continue
        wa, wb = c_all.get(a, 0), c_all.get(b, 0)
        if wa == wb:
            continue
        maj = a if wa > wb else b
        n2_den += 1
        if best == maj:
            n2_ok += 1
    n2_self = (n2_ok / n2_den) if n2_den else 0.0

    per_n: dict[int, PerNCalibrationStats] = {}
    for n_val, rows in sorted(by_n.items()):
        latencies = [float(x.get("response_time_s") or 0.0) for x in rows]
        latencies = [x for x in latencies if x > 0] or [1.0]
        mean_lat = float(statistics.mean(latencies))
        p50 = _percentile(latencies, 50)
        p90 = _percentile(latencies, 90)
        pairs = n_val * (n_val - 1) // 2

        concordant2 = 0
        denom2 = 0
        for row in rows:
            raw = row.get("model_ranking_tags")
            if not raw:
                continue
            tags = [str(x) for x in raw]
            if len(tags) != n_val:
                continue
            for i in range(len(tags)):
                for j in range(i + 1, len(tags)):
                    hi, lo = tags[i], tags[j]  # hi better than lo
                    aw = anchor_winner(hi, lo)
                    if aw is None:
                        continue
                    denom2 += 1
                    if aw == hi:
                        concordant2 += 1

        if n_val == 2:
            fid = n2_self if n2_self > 0 else (concordant2 / denom2 if denom2 else 0.0)
            se_denom = n2_den if n2_den > 0 else denom2
        else:
            fid = (concordant2 / denom2) if denom2 else 0.0
            se_denom = denom2
        # Wald SE for fidelity
        se = (
            (fid * (1 - fid) / se_denom) ** 0.5
            if se_denom > 0
            else 0.0
        )
        info_r = pairs * (max(1e-6, min(1.0, fid)) ** alpha) / max(mean_lat, 0.5)
        per_n[n_val] = PerNCalibrationStats(
            n=n_val,
            calls=len(rows),
            latency_mean=mean_lat,
            latency_p50=p50,
            latency_p90=p90,
            fidelity=fid,
            fidelity_se=se,
            pairs_per_call=pairs,
            info_rate=info_r,
        )

    recommended = fingerprint.n_min
    best_ir = -1.0
    for nv, st in per_n.items():
        if st.info_rate > best_ir:
            best_ir = st.info_rate
            recommended = nv

    full_m = full_pool_tags * (full_pool_tags - 1) // 2 if full_pool_tags >= 2 else 0
    eta_h: float | None = None
    if recommended in per_n and per_n[recommended].info_rate > 0 and full_m > 0:
        eta_h = full_m / per_n[recommended].info_rate / 3600.0

    return CalibrationResult(
        schema_version=1,
        trade_good=trade_good,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        budget_seconds=budget_seconds,
        alpha=alpha,
        fingerprint=fingerprint,
        pool_size=pool_size,
        full_1v1_matchups=full_m,
        n2_self_consistency=n2_self,
        per_n=per_n,
        recommended_n_static=recommended,
        eta_full_1v1_at_recommended_hours=eta_h,
    )


def _empty_result(
    *,
    fingerprint: CalibrationFingerprint,
    trade_good: str,
    budget_seconds: float,
    alpha: float,
    pool_size: int,
    full_pool_tags: int,
) -> CalibrationResult:
    full_m = full_pool_tags * (full_pool_tags - 1) // 2 if full_pool_tags >= 2 else 0
    return CalibrationResult(
        schema_version=1,
        trade_good=trade_good,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        budget_seconds=budget_seconds,
        alpha=alpha,
        fingerprint=fingerprint,
        pool_size=pool_size,
        full_1v1_matchups=full_m,
        n2_self_consistency=0.0,
        per_n={},
        recommended_n_static=fingerprint.n_min,
        eta_full_1v1_at_recommended_hours=None,
    )


def save_calibration_yaml(path: Path, result: CalibrationResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    per_list: list[dict[str, Any]] = []
    for nv in sorted(result.per_n):
        st = result.per_n[nv]
        per_list.append(
            {
                "n": st.n,
                "calls": st.calls,
                "latency_s": {
                    "mean": round(st.latency_mean, 4),
                    "p50": round(st.latency_p50, 4),
                    "p90": round(st.latency_p90, 4),
                },
                "fidelity": round(st.fidelity, 6),
                "fidelity_se": round(st.fidelity_se, 6),
                "pairs_per_call": st.pairs_per_call,
                "info_rate": round(st.info_rate, 6),
            }
        )
    doc: dict[str, Any] = {
        "schema_version": result.schema_version,
        "trade_good": result.trade_good,
        "created_utc": result.created_utc,
        "budget_seconds": result.budget_seconds,
        "alpha": result.alpha,
        "fingerprint": result.fingerprint.to_mapping(),
        "pool_size": result.pool_size,
        "full_1v1_matchups": result.full_1v1_matchups,
        "n2_self_consistency": round(result.n2_self_consistency, 6),
        "per_n": per_list,
        "recommended_n_static": result.recommended_n_static,
        "eta_full_1v1_at_recommended_hours": result.eta_full_1v1_at_recommended_hours,
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")


def load_calibration_yaml(path: Path) -> CalibrationResult | None:
    if not path.is_file():
        return None
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    fp_raw = raw.get("fingerprint")
    if not isinstance(fp_raw, dict):
        return None
    fp = CalibrationFingerprint.from_mapping(fp_raw)
    per_n: dict[int, PerNCalibrationStats] = {}
    for block in raw.get("per_n") or []:
        if not isinstance(block, dict):
            continue
        n_val = int(block["n"])
        lat = block.get("latency_s") or {}
        per_n[n_val] = PerNCalibrationStats(
            n=n_val,
            calls=int(block.get("calls", 0)),
            latency_mean=float(lat.get("mean", 1.0)),
            latency_p50=float(lat.get("p50", 1.0)),
            latency_p90=float(lat.get("p90", 1.0)),
            fidelity=float(block.get("fidelity", 0.0)),
            fidelity_se=float(block.get("fidelity_se", 0.0)),
            pairs_per_call=int(block.get("pairs_per_call", n_val * (n_val - 1) // 2)),
            info_rate=float(block.get("info_rate", 0.0)),
        )
    return CalibrationResult(
        schema_version=int(raw.get("schema_version", 1)),
        trade_good=str(raw.get("trade_good", "good")),
        created_utc=str(raw.get("created_utc", "")),
        budget_seconds=float(raw.get("budget_seconds", 0.0)),
        alpha=float(raw.get("alpha", 2.0)),
        fingerprint=fp,
        pool_size=int(raw.get("pool_size", 0)),
        full_1v1_matchups=int(raw.get("full_1v1_matchups", 0)),
        n2_self_consistency=float(raw.get("n2_self_consistency", 0.0)),
        per_n=per_n,
        recommended_n_static=int(raw.get("recommended_n_static", fp.n_min)),
        eta_full_1v1_at_recommended_hours=(
            float(raw["eta_full_1v1_at_recommended_hours"])
            if raw.get("eta_full_1v1_at_recommended_hours") is not None
            else None
        ),
        raw_yaml_path=path,
    )


def validate_production_calibration(
    config_yaml: Path,
    paths: LabelingPaths,
    fcfg: FeatureGeneratorConfig,
    llm_cfg: LabelingModelConfig,
    *,
    ignore_stale: bool,
) -> tuple[CalibrationResult | None, bool, str | None]:
    """
    Load ``calibration.yaml`` and validate the fingerprint.

    Returns ``(artifact_or_none, use_calibrated_scheduler, fatal_error_message)``.
    ``fatal_error_message`` is set when a stale artifact must not be used and
    ``ignore_stale`` is false.
    """
    yp = Path(config_yaml).resolve()
    n_min = llm_cfg.candidates_per_prompt_min
    n_max = llm_cfg.candidates_per_prompt_max
    live = compute_live_fingerprint(yp, fcfg, llm_cfg, paths, n_min=n_min, n_max=n_max)
    stored = load_calibration_yaml(paths.calibration_yaml)
    if stored is None:
        return None, False, None
    ok, reason = fingerprint_matches(stored.fingerprint, live)
    if ok:
        return stored, True, None
    if ignore_stale:
        return stored, True, reason
    return None, False, reason or "stale calibration.yaml (run --calibrate)"


def _print_calibration_banner(
    *,
    yp: Path,
    paths: LabelingPaths,
    budget_seconds: float,
    grid_eff: tuple[int, ...],
    full_tags_n: int,
    full_matchups: int,
    pool: list[str],
    cal_runs_path: Path,
    model_name: str,
    verbose: bool,
) -> None:
    if not verbose:
        return
    preview = ", ".join(pool[:8]) + (" ..." if len(pool) > 8 else "")
    print(
        f"[calibrate] === calibration sweep ===\n"
        f"[calibrate] config: {yp}\n"
        f"[calibrate] model: {model_name}  goods_data_dir: {paths.goods_data_dir}\n"
        f"[calibrate] wall_budget: {budget_seconds:.0f}s  (~{budget_seconds / 60:.1f} min)\n"
        f"[calibrate] N grid (prompt sizes tested): {', '.join(str(x) for x in grid_eff)}\n"
        f"[calibrate] full_baseline_pool: {full_tags_n} tags  "
        f"=> C(n,2) pairwise matchups if fully exhaustive: {full_matchups}\n"
        f"[calibrate] calibration_tag_pool: {len(pool)} canonical tags\n"
        f"[calibrate]   sample: {preview}\n"
        f"[calibrate] phase_1: N=2 only for first ~50% of wall budget (N=2 anchor trials)\n"
        f"[calibrate] phase_2: remaining time, random N in grid\\{{2}} weighted by (N-2)/latency_est\n"
        f"[calibrate] log: {cal_runs_path}\n"
        f"[calibrate] (each line below is one LLM call; fidelity is computed after all trials)\n",
        flush=True,
    )


def _print_calibration_trial_line(
    *,
    run_idx: int,
    phase: str,
    n_call: int,
    parse_ok: bool,
    llm_s: float,
    t0: float,
    deadline: float,
    verbose: bool,
) -> None:
    if not verbose:
        return
    now = time.monotonic()
    elapsed = now - t0
    remaining = max(0.0, deadline - now)
    err = "" if parse_ok else "  PARSE_FAIL"
    print(
        f"[calibrate] run {run_idx}  phase={phase}  N={n_call}  parse_ok={parse_ok}  "
        f"llm_s={llm_s:.2f}  elapsed={elapsed:.1f}s  budget_left={remaining:.1f}s{err}",
        flush=True,
    )


def _print_calibration_summary(
    result: CalibrationResult,
    runs_df: pl.DataFrame,
    *,
    wall_used_s: float,
    budget_s: float,
    yaml_path: Path,
    grid_eff: tuple[int, ...],
    verbose: bool,
) -> None:
    if not verbose:
        return
    util = 100.0 * wall_used_s / budget_s if budget_s > 0 else 0.0
    print("\n[calibrate] -------- summary --------", flush=True)
    print(
        f"[calibrate] wall_time_used={wall_used_s:.1f}s  budget={budget_s:.1f}s  "
        f"time_utilization~{util:.0f}%",
        flush=True,
    )
    n_total = 0
    if not runs_df.is_empty() and "calibration_n" in runs_df.columns:
        r = runs_df
        if "parse_ok" in r.columns:
            g = r.group_by("calibration_n").agg(
                pl.len().alias("calls"),
                pl.col("parse_ok").cast(pl.Int64).sum().alias("parse_ok_true"),
            )
            print("[calibrate] trials by prompt size N:", flush=True)
            for row in g.sort("calibration_n").iter_rows(named=True):
                n_val = int(row["calibration_n"])
                calls = int(row["calls"])
                ok = int(row["parse_ok_true"])
                n_total += calls
                print(
                    f"[calibrate]   N={n_val}:  calls={calls}  parse_ok={ok}  parse_fail={calls - ok}",
                    flush=True,
                )
        else:
            g = r.group_by("calibration_n").len()
            print("[calibrate] trials by N (no parse_ok column):", flush=True)
            for row in g.sort("calibration_n").iter_rows(named=True):
                print(f"[calibrate]   N={int(row['calibration_n'])}:  calls={row['len']}", flush=True)
    print(f"[calibrate] total_llm_calls={n_total}", flush=True)
    if n_total == 0:
        print(
            "[calibrate] WARNING: no LLM rows logged — check connectivity and goods_data_dir.",
            flush=True,
        )
    print(
        f"[calibrate] n2_self_consistency (1v1 baseline on pooled pairs): {result.n2_self_consistency:.4f}",
        flush=True,
    )
    print("[calibrate] aggregated curve (used for production scheduler):", flush=True)
    for nv in sorted(result.per_n):
        st = result.per_n[nv]
        print(
            f"[calibrate]   N={nv:2d}  calls={st.calls:4d}  latency_mean={st.latency_mean:6.2f}s  "
            f"fidelity={st.fidelity:.4f}  pairs/call={st.pairs_per_call:2d}  "
            f"info_rate={st.info_rate:.4f}",
            flush=True,
        )
    missing = [n for n in grid_eff if n not in result.per_n]
    if missing:
        print(
            f"[calibrate] NOTE: no parseable data for N in {missing} (need ≥1 successful call per N).",
            flush=True,
        )
    eta = result.eta_full_1v1_at_recommended_hours
    eta_txt = f"{eta:.1f} h" if eta is not None else "n/a"
    print(
        f"[calibrate] recommended_n_static={result.recommended_n_static}  "
        f"(max static info_rate on curve)  heuristic_full_pool_eta≈{eta_txt}",
        flush=True,
    )
    print(f"[calibrate] wrote {yaml_path}", flush=True)


def run_calibration(
    config_yaml: Path | str,
    *,
    budget_seconds: float = DEFAULT_CALIBRATION_BUDGET_SECONDS,
    pool_size: int | None = None,
    grid: tuple[int, ...] | None = None,
    alpha: float = 2.0,
    rng: random.Random | None = None,
    verbose: bool = True,
) -> CalibrationResult:
    """
    Run timed calibration LLM calls; write ``calibration_runs.parquet`` and ``calibration.yaml``.

    When *verbose* is true (default), prints a startup banner, one line per LLM call, and a
    summary table (trials per *N*, latency, fidelity, info_rate).
    """
    from .prepared import build_static_ranking_request
    from .run import execute_labeling_request

    yp = Path(config_yaml).resolve()
    paths = load_labeling_config(yp)
    fcfg, llm_cfg = feature_and_llm_config(yp)
    n_min = llm_cfg.candidates_per_prompt_min
    n_max = llm_cfg.candidates_per_prompt_max
    rng = rng or random.Random()
    ps = pool_size if pool_size is not None else DEFAULT_CALIBRATION_POOL_SIZE
    pool = pick_calibration_pool(yp, fcfg, paths, pool_size=ps, rng=rng)
    full_tags_n = len(_load_df_and_maps(yp, fcfg, paths)[2])
    full_matchups = full_tags_n * (full_tags_n - 1) // 2 if full_tags_n >= 2 else 0
    grid_eff = tuple(grid) if grid is not None else DEFAULT_CALIBRATION_GRID
    grid_eff = tuple(sorted({max(n_min, min(n_max, x)) for x in grid_eff}))
    if not grid_eff:
        grid_eff = (n_min,)

    live_fp = compute_live_fingerprint(yp, fcfg, llm_cfg, paths, n_min=n_min, n_max=n_max)

    cal_runs_path = paths.calibration_runs_parquet
    if cal_runs_path.is_file():
        cal_runs_path.unlink()

    _print_calibration_banner(
        yp=yp,
        paths=paths,
        budget_seconds=budget_seconds,
        grid_eff=grid_eff,
        full_tags_n=full_tags_n,
        full_matchups=full_matchups,
        pool=pool,
        cal_runs_path=cal_runs_path,
        model_name=llm_cfg.model_name,
        verbose=verbose,
    )

    t0 = time.monotonic()
    deadline = t0 + budget_seconds
    phase1_end = t0 + 0.5 * budget_seconds
    rest_ns = [n for n in grid_eff if n != 2]
    latency_est: dict[int, float] = {n: 10.0 for n in grid_eff}
    run_idx = 0

    def _one_call(n_call: int, phase: str) -> bool:
        nonlocal run_idx
        if len(pool) < n_call:
            return False
        tags = rng.sample(pool, n_call)
        rng.shuffle(tags)
        prepared = build_static_ranking_request(
            yp, fcfg, llm_cfg, paths, rng=rng, shuffled_tags=tags
        )
        trial_id = run_idx
        row = execute_labeling_request(
            llm_cfg,
            prepared,
            runs_path=cal_runs_path,
            update_openskill=False,
            labels_path=None,
            extra_row_fields={
                "run_mode": "calibration",
                "calibration_n": n_call,
                "calibration_trial": trial_id,
            },
        )
        run_idx += 1
        last_lat = float(row.get("response_time_s") or 0.0)
        ok = bool(row.get("parse_ok"))
        latency_est[n_call] = 0.7 * latency_est[n_call] + 0.3 * max(last_lat, 0.5)
        _print_calibration_trial_line(
            run_idx=run_idx,
            phase=phase,
            n_call=n_call,
            parse_ok=ok,
            llm_s=last_lat,
            t0=t0,
            deadline=deadline,
            verbose=verbose,
        )
        return True

    # Phase 1: ~50% wall-clock budget on N=2 (anchor pairs).
    if 2 in grid_eff:
        while time.monotonic() < min(phase1_end, deadline):
            _one_call(2, "anchor_n2")
    # Phase 2: remaining time split across N>2 weighted by (n-2)/latency_est.
    while time.monotonic() < deadline:
        if not rest_ns:
            if 2 in grid_eff and len(pool) >= 2:
                _one_call(2, "fill_n2")
            else:
                break
            continue
        eligible = [n for n in rest_ns if n <= len(pool)]
        if not eligible:
            if 2 in grid_eff and len(pool) >= 2:
                _one_call(2, "fill_n2")
            else:
                break
            continue
        weights = [max(1e-6, (n - 2) / max(latency_est[n], 0.5)) for n in eligible]
        chosen = rng.choices(eligible, weights=weights, k=1)[0]
        _one_call(chosen, "sweep")

    wall_used = time.monotonic() - t0
    runs_df = load_runs(cal_runs_path)
    result = aggregate_calibration_runs(
        runs_df,
        alpha=alpha,
        pool_size=len(pool),
        full_pool_tags=full_tags_n,
        trade_good=paths.trade_good,
        budget_seconds=budget_seconds,
        fingerprint=live_fp,
    )
    result.fingerprint = live_fp
    save_calibration_yaml(paths.calibration_yaml, result)
    _print_calibration_summary(
        result,
        runs_df,
        wall_used_s=wall_used,
        budget_s=budget_seconds,
        yaml_path=paths.calibration_yaml,
        grid_eff=grid_eff,
        verbose=verbose,
    )
    return result
