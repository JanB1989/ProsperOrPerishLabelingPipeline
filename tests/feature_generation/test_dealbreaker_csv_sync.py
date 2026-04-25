from __future__ import annotations

import csv

from feature_generation.dealbreaker_csv import sync_dealbreaker_csv


def _write_config(path, columns: list[str]) -> None:
    blocks = "\n".join(f"  {c}:\n    used: false\n    kind: categorical" for c in columns)
    path.write_text(
        f"""
trade_good: test
dealbreaker_rules_csv: dealbreakers.csv
location_features:
{blocks}
""".lstrip(),
        encoding="utf-8",
    )


def test_sync_dealbreaker_csv_matches_config_columns_and_preserves_rows(tmp_path) -> None:
    cfg = tmp_path / "config.yaml"
    _write_config(cfg, ["a", "b"])

    first = sync_dealbreaker_csv(cfg)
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

    _write_config(cfg, ["a", "c"])
    second = sync_dealbreaker_csv(cfg)

    assert second.added_columns == ("c",)
    assert second.removed_columns == ("b",)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert rows[0]["a"] == "x"
    assert rows[0]["c"] == ""
    assert "b" not in rows[0]
