from __future__ import annotations

import random
import textwrap
from pathlib import Path

import polars as pl

from goods_labeler.location_templates import (
    EvaluatorSpec,
    annotate_location_template_changes,
    apply_location_template_overlay,
    detect_location_template_changes,
    load_current_location_templates,
    parse_location_templates_text,
    prepare_focused_labeling_request,
    _focused_target_metrics,
)


def test_location_template_overlay_detects_raw_and_nonraw_changes(tmp_path: Path) -> None:
    baseline = _baseline()
    templates = parse_location_templates_text(
        """
        loc_a = { topography = mountains vegetation = woods climate = continental religion = catholic culture = a raw_material = saffron natural_harbor_suitability = 0.25 movement_assistance = easy }
        loc_b = { topography = flatland vegetation = woods climate = continental religion = catholic culture = a raw_material = wine natural_harbor_suitability = 0.50 }
        loc_c = { topography = mountains vegetation = woods climate = continental religion = catholic culture = a raw_material = saffron natural_harbor_suitability = 0.75 }
        """
    )

    report = detect_location_template_changes(baseline, templates)
    overlaid = apply_location_template_overlay(baseline, templates)

    assert report.field_counts == {"raw_material": 1, "topography": 1}
    assert report.unmodeled_current_fields == ("movement_assistance",)
    row = report.changes.filter(pl.col("location_tag") == "loc_a").row(0, named=True)
    assert row["old_raw_material"] == "cotton"
    assert row["new_raw_material"] == "saffron"
    assert "raw_material" in row["changed_fields"]
    assert overlaid.filter(pl.col("location_tag") == "loc_a")["raw_material"][0] == "saffron"
    assert overlaid.filter(pl.col("location_tag") == "loc_a")["topography"][0] == "mountains"


def test_location_change_annotation_uses_old_new_raw_goods_and_used_nonraw_fields(
    tmp_path: Path,
) -> None:
    baseline = _baseline()
    templates = parse_location_templates_text(
        """
        loc_a = { topography = hills vegetation = woods climate = continental religion = catholic culture = a raw_material = saffron natural_harbor_suitability = 0.25 }
        loc_b = { topography = mountains vegetation = woods climate = continental religion = catholic culture = a raw_material = wine natural_harbor_suitability = 0.50 }
        loc_c = { topography = mountains vegetation = woods climate = continental religion = catholic culture = a raw_material = saffron natural_harbor_suitability = 0.75 }
        """
    )
    cotton = _write_good(tmp_path, "cotton", baseline)
    saffron = _write_good(tmp_path, "saffron", baseline)
    wine = _write_good(tmp_path, "wine", baseline)

    report = detect_location_template_changes(baseline, templates)
    annotated = annotate_location_template_changes(
        report.changes,
        overlaid_baseline=apply_location_template_overlay(baseline, templates),
        evaluators=[
            EvaluatorSpec("cotton", cotton),
            EvaluatorSpec("saffron", saffron),
            EvaluatorSpec("wine", wine),
        ],
    )

    loc_a = annotated.filter(pl.col("location_tag") == "loc_a").row(0, named=True)
    assert loc_a["affected_goods"] == "cotton|saffron"
    assert loc_a["labelable"] is True
    loc_b = annotated.filter(pl.col("location_tag") == "loc_b").row(0, named=True)
    assert loc_b["affected_goods"] == "cotton|saffron|wine"


def test_location_template_load_order_resolves_vanilla_path(tmp_path: Path) -> None:
    vanilla = tmp_path / "vanilla"
    template_path = vanilla / "game" / "in_game" / "map_data" / "location_templates.txt"
    template_path.parent.mkdir(parents=True)
    template_path.write_text("loc = { raw_material = saffron }\n", encoding="utf-8")
    load_order = tmp_path / "constructor.load_order.toml"
    load_order.write_text(
        textwrap.dedent(
            f"""
            [paths]
            vanilla_root = "{vanilla.as_posix()}"

            [profiles]
            constructor = ["vanilla"]
            """
        ).strip(),
        encoding="utf-8",
    )

    templates, source = load_current_location_templates(load_order_path=load_order)

    assert templates["loc"]["raw_material"] == "saffron"
    assert source.paths == (template_path.resolve(),)


def test_focused_prompt_forces_target_canonical_tags(tmp_path: Path) -> None:
    baseline = _baseline()
    cfg = _write_good(tmp_path, "saffron", baseline)

    prepared = prepare_focused_labeling_request(
        cfg,
        ["loc_c"],
        baseline=baseline,
        rng=random.Random(1),
    )

    assert "loc_c" in prepared.shuff_tags
    assert prepared.n >= 2


def test_focused_metrics_skip_rows_that_no_longer_normalize(tmp_path: Path) -> None:
    runs_path = tmp_path / "runs.parquet"
    pl.DataFrame(
        {
            "round_index": [0],
            "shuffled_location_tags": [["stale", "loc_a"]],
            "model_ranking_tags": [["stale", "loc_a"]],
            "parse_ok": [True],
        }
    ).write_parquet(runs_path)

    appearances, sigma = _focused_target_metrics(
        runs_path,
        ["loc_a"],
        ["loc_a"],
        normalize_ranking_tags=lambda tags: None if "stale" in tags else tags,
    )

    assert appearances == {"loc_a": 0}
    assert "loc_a" in sigma


def _baseline() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "location_id": [1, 2, 3],
            "location_tag": ["loc_a", "loc_b", "loc_c"],
            "raw_material": ["cotton", "wine", "saffron"],
            "topography": ["hills", "flatland", "mountains"],
            "vegetation": ["woods", "woods", "woods"],
            "climate": ["continental", "continental", "continental"],
            "religion": ["catholic", "catholic", "catholic"],
            "culture": ["a", "a", "a"],
            "natural_harbor_suitability": [0.25, 0.50, 0.75],
        }
    )


def _write_good(tmp_path: Path, good: str, baseline: pl.DataFrame) -> Path:
    good_dir = tmp_path / good
    good_dir.mkdir()
    baseline_path = tmp_path / "baseline.parquet"
    if not baseline_path.exists():
        baseline.write_parquet(baseline_path)
    (good_dir / "prompt.py").write_text(
        textwrap.dedent(
            """
            def system_message():
                return "system"

            def build_user_message(*, n, shuffled_tags, df, features, trade_good):
                return "\\n".join(shuffled_tags)
            """
        ).strip(),
        encoding="utf-8",
    )
    config = good_dir / "config.yaml"
    config.write_text(
        textwrap.dedent(
            f"""
            trade_good: {good}
            baseline_parquet: ../baseline.parquet
            goods_data_dir: ../goods_data/{good}
            labeling_model_config:
              model_name: test
              model_url: http://127.0.0.1
              api_key: test
              candidates_per_prompt: 2
              candidates_per_prompt_min: 2
              candidates_per_prompt_max: 3
              temperature: 0
              max_tokens: 128
              thinking_mode: false
              llm_attempts: 1
              llm_retry_backoff: 0
            location_features:
              location_id:
                used: false
                kind: identifier
              location_tag:
                used: false
                kind: identifier
              raw_material:
                used: false
                kind: categorical
              topography:
                used: true
                kind: categorical
                label: Topography
                values:
                  hills: hills
                  flatland: flatland
                  mountains: mountains
              vegetation:
                used: false
                kind: categorical
              climate:
                used: false
                kind: categorical
              religion:
                used: false
                kind: categorical
              culture:
                used: false
                kind: categorical
              natural_harbor_suitability:
                used: false
                kind: numeric
            """
        ).strip(),
        encoding="utf-8",
    )
    return config
