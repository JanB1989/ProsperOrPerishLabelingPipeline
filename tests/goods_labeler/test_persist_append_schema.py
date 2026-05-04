"""Regression: append_run must not crash when reference Parquet has Null-typed columns."""

from __future__ import annotations

import datetime
import tempfile
from pathlib import Path

import polars as pl

from goods_labeler.persist import append_run, load_runs


def test_append_widens_null_parse_error_column_to_string():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fish_ranking_runs.parquet"
        # Simulate an older file: parse_error always null -> Null dtype; empty hash list -> List(Null)
        ts = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
        base = pl.DataFrame(
            {
                "ts_utc": pl.Series([ts], dtype=pl.Datetime(time_zone="UTC")),
                "round_index": pl.Series([0], dtype=pl.Int64),
                "hash_seed": pl.Series([1], dtype=pl.Int64),
                "shuffled_input_hashes": pl.Series([[]], dtype=pl.List(pl.Null)),
                "shuffled_location_tags": pl.Series([[]], dtype=pl.List(pl.String)),
                "model_ranking_tags": pl.Series([[]], dtype=pl.List(pl.String)),
                "parse_ok": pl.Series([True], dtype=pl.Boolean),
                "parse_error": pl.Series([None], dtype=pl.Null),
                "response_time_s": pl.Series([1.0], dtype=pl.Float64),
                "reasoning": pl.Series([None], dtype=pl.Null),
                "model_name": pl.Series(["m"], dtype=pl.String),
                "raw_assistant": pl.Series([""], dtype=pl.String),
            }
        )
        base.write_parquet(p)

        append_run(
            p,
            {
                "ts_utc": datetime.datetime.now(datetime.timezone.utc),
                "round_index": 1,
                "hash_seed": 1,
                "shuffled_input_hashes": [],
                "shuffled_location_tags": [],
                "model_ranking_tags": [],
                "parse_ok": False,
                "parse_error": "no json object in response",
                "response_time_s": 0.0,
                "reasoning": None,
                "model_name": "m",
                "raw_assistant": "",
            },
        )
        out = pl.read_parquet(p)
        assert out.height == 2
        assert out["parse_error"].dtype == pl.String
        assert out["parse_error"][1] == "no json object in response"


def test_load_runs_empty_schema_has_string_parse_error():
    df = load_runs(Path("/nonexistent/parquet.parquet"))
    assert df.schema["parse_error"] == pl.String
