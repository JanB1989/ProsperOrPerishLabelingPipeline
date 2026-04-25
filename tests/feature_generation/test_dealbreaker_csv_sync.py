from __future__ import annotations

import csv

import polars as pl

from feature_generation.config import used_source_column_names
from feature_generation.dealbreaker_csv import META_COLUMNS, sync_dealbreaker_csv


def _write_fixture(tmp_path, *, b_used: bool, c_used: bool) -> object:
    baseline = tmp_path / "baseline.parquet"
    pl.DataFrame({"a": ["x"], "b": ["y"], "c": ["z"]}).write_parquet(baseline)

    def block(name: str, used: bool, label: str, values: dict[str, str]) -> str:
        u = "true" if used else "false"
        if not values:
            return f"  {name}:\n    used: {u}\n    kind: categorical\n"
        vals = "\n".join(f"      {k}: {v}" for k, v in values.items())
        return (
            f"  {name}:\n    used: {u}\n    kind: categorical\n"
            f"    label: {label}\n    values:\n{vals}\n"
        )

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "\n".join(
            [
                "trade_good: test",
                "baseline_parquet: baseline.parquet",
                "dealbreaker_rules_csv: dealbreakers.csv",
                "location_features:",
                block("a", True, "A", {"x": "x"}),
                block("b", b_used, "B", {"y": "y"} if b_used else {}),
                block("c", c_used, "C", {"z": "z"} if c_used else {}),
            ]
        ),
        encoding="utf-8",
    )
    return cfg


def test_sync_dealbreaker_csv_matches_used_columns_and_preserves_rows(tmp_path) -> None:
    cfg = _write_fixture(tmp_path, b_used=True, c_used=False)

    first = sync_dealbreaker_csv(cfg)
    assert first.columns == ("name", "enabled", "comment", "a", "b")
    assert first.columns[3:] == used_source_column_names(cfg)
    assert first.added_columns == ("a", "b")
    assert first.removed_columns == ()

    csv_path = tmp_path / "dealbreakers.csv"
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first.columns))
        writer.writerow(
            {
                "name": "rule",
                "enabled": "true",
                "comment": "keep me",
                "a": "x",
                "b": "y",
            }
        )

    cfg2 = _write_fixture(tmp_path, b_used=False, c_used=True)
    second = sync_dealbreaker_csv(cfg2)

    assert second.columns == ("name", "enabled", "comment", "a", "c")
    assert second.columns[3:] == used_source_column_names(cfg2)
    assert second.added_columns == ("c",)
    assert second.removed_columns == ("b",)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert rows[0]["a"] == "x"
    assert rows[0]["c"] == ""
    assert "b" not in rows[0]


def test_sync_dealbreaker_csv_strips_unused_parquet_columns_from_header(tmp_path) -> None:
    """Regression: CSV must not retain location_features with used: false."""
    baseline = tmp_path / "baseline.parquet"
    pl.DataFrame(
        {"a": ["x"], "b": ["y"], "c": ["z"], "d": ["w"]},
    ).write_parquet(baseline)

    def cat_block(name: str, used: bool, label: str, values: dict[str, str]) -> str:
        u = "true" if used else "false"
        vals = "\n".join(f"      {k}: {v}" for k, v in values.items())
        return (
            f"  {name}:\n    used: {u}\n    kind: categorical\n"
            f"    label: {label}\n    values:\n{vals}\n"
        )

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "\n".join(
            [
                "trade_good: test",
                "baseline_parquet: baseline.parquet",
                "dealbreaker_rules_csv: dealbreakers.csv",
                "location_features:",
                cat_block("a", True, "A", {"x": "x"}),
                cat_block("b", False, "B", {}),
                cat_block("c", False, "C", {}),
                cat_block("d", False, "D", {}),
            ]
        ),
        encoding="utf-8",
    )

    wide = ",".join([*META_COLUMNS, "a", "b", "c", "d"]) + "\n"
    (tmp_path / "dealbreakers.csv").write_text(wide, encoding="utf-8")

    r = sync_dealbreaker_csv(cfg)
    expected = ("name", "enabled", "comment", "a")
    assert r.columns == expected
    assert set(r.removed_columns) == {"b", "c", "d"}
    assert used_source_column_names(cfg) == ("a",)

    with (tmp_path / "dealbreakers.csv").open(encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert header == list(expected)
    forbidden = {"b", "c", "d", "productivity", "location_tag", "religion", "province"}
    assert forbidden.isdisjoint(header)
