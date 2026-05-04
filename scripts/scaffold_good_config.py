#!/usr/bin/env python3
"""Emit a starter ``config.yaml`` fragment from a baseline locations parquet.

Every parquet column appears under ``location_features`` with ``used: false``.
Categorical columns include ``values`` mapping each observed value to itself (documentation).
High-cardinality categoricals (> ``--max-values`` distinct) get an empty ``values:`` placeholder.

Usage::

    uv run python scripts/scaffold_good_config.py base_data/locations_with_raw_material.parquet \\
        -o GoodsEvaluator/wheat/config.yaml.new
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


_NUMERIC_DTYPES = frozenset(
    {
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
    }
)
_STRINGLIKE = frozenset({pl.Utf8, pl.String, pl.Categorical, pl.Enum})


def _infer_kind(series: pl.Series, col: str) -> str:
    dt = series.dtype
    if dt == pl.Boolean:
        return "boolean"
    if dt in _NUMERIC_DTYPES:
        if col.endswith("_id") or col.endswith("_hex") or col == "location_tag":
            return "identifier"
        return "numeric"
    if dt in _STRINGLIKE:
        return "categorical"
    return "categorical"


def _yaml_escape(s: str) -> str:
    if (
        any(ch in s for ch in ":\"'#")
        or s.startswith((" ", "\\"))
        or not s.strip()
        or s.lower() in {"yes", "no", "null", "true", "false"}
    ):
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return s


def _indent_block(lines: list[str], spaces: str) -> str:
    return "\n".join(spaces + ln if ln.strip() else ln for ln in lines)


def scaffold_location_features(
    parquet_path: Path,
    *,
    max_values: int,
) -> str:
    df = pl.read_parquet(parquet_path)
    chunks: list[str] = []

    for col in df.columns:
        s = df[col]
        kind = _infer_kind(s, col)
        chunks.append(f"  {col}:")
        chunks.append("    used: false")
        chunks.append(f"    kind: {kind}")

        if kind == "categorical":
            n_unique = int(s.drop_nulls().n_unique())
            vals = sorted({str(x) for x in s.drop_nulls().unique().to_list()}, key=lambda x: x.lower())
            if not vals:
                chunks.append("    values: {}")
            elif len(vals) > max_values:
                chunks.append(f"    # values: omit scaffold — {n_unique} distinct (> max_values={max_values})")
            else:
                chunks.append("    values:")
                for raw in vals:
                    disp = raw
                    chunks.append(f"      {_yaml_escape(raw)}: {_yaml_escape(disp)}")
        chunks.append("")
    return "\n".join(chunks).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "parquet",
        type=Path,
        help="Baseline locations parquet (same schema as evaluator baseline_parquet)",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write full starter YAML here (stdout if omitted)",
    )
    ap.add_argument(
        "--trade-good",
        default="REPLACE_ME",
        help="trade_good value in the generated header",
    )
    ap.add_argument(
        "--max-values",
        type=int,
        default=400,
        help="Skip per-value listing for categoricals with more distinct values than this",
    )
    args = ap.parse_args()

    pq = args.parquet.expanduser().resolve()
    if not pq.is_file():
        raise SystemExit(f"not found: {pq}")

    body = scaffold_location_features(pq, max_values=args.max_values)
    text = (
        "# Starter scaffold — replace trade_good, paths, toggles, labels, transforms.\n"
        f"trade_good: {args.trade_good}\n\n"
        f"hash_seed: 913347232\n\n"
        "goods_data_dir: ../../goods_data/REPLACE_GOOD\n"
        "reset_data: false\n"
        "runs_filename: REPLACE_GOOD_ranking_runs.parquet\n"
        "results_filename: REPLACE_GOOD_labels.parquet\n\n"
        f"baseline_parquet: ../../base_data/{pq.name}\n\n"
        "openskill_window_size: 5\n\n"
        "location_features:\n"
        f"{body}"
        "\nlabeling_model_config:\n"
        "  model_name: REPLACE\n"
        "  model_url: http://127.0.0.1:1234\n"
        "  api_key: lm-studio\n"
        "  canditates_per_prompt: 5\n"
        "  candidates_per_prompt_min: 2\n"
        "  candidates_per_prompt_max: 11\n"
        "  adaptive_history_rounds: 30\n"
        "  temperature: 1.0\n"
        "  max_tokens: 65536\n"
        "  thinking_mode: true\n"
        '  separator: "\\n"\n'
        "  llm_attempts: 10\n"
        "  llm_retry_backoff: 1.0\n\n"
        "testing_config:\n"
        "  identical_prompt_repeats: 0\n"
        "  fixed_prompt_seed: 42\n"
        "  result_filename: REPLACE_GOOD_stability_runs.parquet\n"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
