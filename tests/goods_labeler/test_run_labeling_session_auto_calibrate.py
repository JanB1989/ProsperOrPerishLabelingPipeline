"""``run_labeling_session`` runs calibration when goods_data_dir has no calibration.yaml."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from goods_labeler.run import run_labeling_session


def _write_minimal_evaluator(tmp_path: Path, *, budget: float = 333.0, pool: int = 7) -> Path:
    gd = tmp_path / "gd"
    gd.mkdir(parents=True, exist_ok=True)
    baseline = tmp_path / "baseline.parquet"
    pl.DataFrame(
        {
            "location_tag": ["loc_a", "loc_b"],
            "raw_material": ["auto_cal_tg", "auto_cal_tg"],
        }
    ).write_parquet(baseline)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
trade_good: auto_cal_tg
hash_seed: 1
goods_data_dir: gd
baseline_parquet: baseline.parquet
calibration_config:
  budget_seconds: {budget}
  pool_size: {pool}
  grid: [2, 5]
  alpha: 2.0
location_features:
  location_tag:
    used: false
    kind: identifier
  raw_material:
    used: true
    kind: categorical
    label: RM
    values:
      auto_cal_tg: {{label: auto_cal_tg}}
labeling_model_config:
  model_name: test
  model_url: http://127.0.0.1:1
  api_key: x
  candidates_per_prompt: 5
  candidates_per_prompt_min: 2
  candidates_per_prompt_max: 10
  adaptive_history_rounds: 5
  temperature: 0.0
  max_tokens: 100
  thinking_mode: false
  separator: "\\n"
  llm_attempts: 1
  llm_retry_backoff: 1.0
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / "prompt.py").write_text("# test prompt module\n", encoding="utf-8")
    return cfg


def test_session_invokes_run_calibration_with_yaml_scheduler_defaults(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_minimal_evaluator(tmp_path, budget=333.0, pool=7)
    calls: list[dict] = []

    def fake_run_calibration(yp, **kwargs: object) -> None:
        calls.append({"yp": yp, **kwargs})

    def stop_session(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("goods_labeler.calibration.run_calibration", fake_run_calibration)
    monkeypatch.setattr("goods_labeler.run.run_labeling_round", stop_session)

    run_labeling_session(cfg, reset_data_override=False)

    assert len(calls) == 1
    kw = calls[0]
    assert kw["budget_seconds"] == pytest.approx(333.0)
    assert kw["pool_size"] == 7
    assert kw["grid"] == (2, 5)
    assert kw["alpha"] == pytest.approx(2.0)
    assert kw["verbose"] is True


def test_session_skips_auto_calibration_when_calibration_yaml_exists(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_minimal_evaluator(tmp_path)
    gd = tmp_path / "gd"
    (gd / "calibration.yaml").write_text(
        "schema_version: 1\ntrade_good: auto_cal_tg\n"
        "created_utc: '2000-01-01T00:00:00Z'\n"
        "budget_seconds: 1.0\n"
        "alpha: 2.0\n"
        "fingerprint:\n"
        "  model_name: test\n"
        "  temperature: 0.0\n"
        "  thinking_mode: false\n"
        "  max_tokens: 100\n"
        "  feature_hash_seed: 1\n"
        "  location_features_sha256: deadbeef\n"
        "  prompt_module_sha256: cafebabe\n"
        "  n_min: 2\n"
        "  n_max: 10\n"
        "pool_size: 2\n"
        "full_1v1_matchups: 0\n"
        "n2_self_consistency: 0.5\n"
        "per_n: []\n"
        "recommended_n_static: 2\n"
        "eta_full_1v1_at_recommended_hours: null\n",
        encoding="utf-8",
    )

    calls: list[object] = []

    def fake_run_calibration(*_a: object, **_k: object) -> None:
        calls.append(True)

    def stop_session(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("goods_labeler.calibration.run_calibration", fake_run_calibration)
    monkeypatch.setattr("goods_labeler.run.run_labeling_round", stop_session)

    run_labeling_session(
        cfg,
        reset_data_override=False,
        ignore_stale_calibration=True,
    )

    assert calls == []
