"""Load / append ranking-runs Parquet (one row per LLM call)."""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl


def _align_pair_for_append(old: pl.DataFrame, new: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Make *old* and *new* dtype-compatible on shared columns so ``pl.concat`` succeeds.

    Parquet files where a column was always null often have ``pl.Null`` dtype; the first
    row with a real string (e.g. ``parse_error``) cannot be cast *to* Null. In that case
    widen the existing column on *old* to match *new* instead.
    """
    old_mut = old
    new_mut = new
    for name in new_mut.columns:
        if name not in old_mut.schema:
            continue
        odt = old_mut.schema[name]
        ndt = new_mut.schema[name]
        if odt == ndt:
            continue
        if odt == pl.Null:
            old_mut = old_mut.with_columns(pl.col(name).cast(ndt))
        elif (
            isinstance(odt, pl.List)
            and isinstance(ndt, pl.List)
            and odt.inner == pl.Null
        ):
            # Older files: empty ``[]`` columns inferred as ``List(Null)``; new rows use
            # ``List(UInt64)`` for ``shuffled_input_hashes``.
            old_mut = old_mut.with_columns(pl.col(name).cast(ndt))
        elif ndt == pl.Null:
            new_mut = new_mut.with_columns(pl.col(name).cast(odt))
        elif (
            isinstance(ndt, pl.List)
            and isinstance(odt, pl.List)
            and ndt.inner == pl.Null
        ):
            new_mut = new_mut.with_columns(pl.col(name).cast(odt))
        else:
            new_mut = new_mut.with_columns(pl.col(name).cast(odt))
    return old_mut, new_mut


def _coerce_runs_hash_lists(new: pl.DataFrame) -> pl.DataFrame:
    """Match :func:`load_runs` empty schema: hash lists are ``List(UInt64)``, not inferred ``Int64``."""
    if "shuffled_input_hashes" in new.columns:
        new = new.with_columns(pl.col("shuffled_input_hashes").cast(pl.List(pl.UInt64)))
    return new


def load_runs(path: Path) -> pl.DataFrame:
    p = Path(path)
    if not p.is_file():
        return pl.DataFrame(
            schema={
                "ts_utc": pl.Datetime(time_zone="UTC"),
                "round_index": pl.Int64,
                "hash_seed": pl.Int64,
                "shuffled_input_hashes": pl.List(pl.UInt64),
                "shuffled_location_tags": pl.List(pl.String),
                "model_ranking_tags": pl.List(pl.String),
                "parse_ok": pl.Boolean,
                "parse_error": pl.String,
                "response_time_s": pl.Float64,
                "reasoning": pl.String,
                "model_name": pl.String,
                "raw_assistant": pl.String,
            }
        )
    return pl.read_parquet(p)


def next_round_index(runs: pl.DataFrame) -> int:
    if runs.is_empty() or "round_index" not in runs.columns:
        return 0
    return int(runs["round_index"].max()) + 1


def append_run(path: Path, row: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = _coerce_runs_hash_lists(pl.DataFrame([row]))
    if p.is_file() and p.stat().st_size > 0:
        old = pl.read_parquet(p)
        old, new = _align_pair_for_append(old, new)
        out = pl.concat([old, new], how="diagonal")
    else:
        out = new
    out.write_parquet(p)


def utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def clear_goods_data_parquets(goods_data_dir: Path) -> int:
    """
    Remove every ``*.parquet`` directly under *goods_data_dir*.

    Returns the number of files deleted. Creates the directory if missing.
    """
    g = Path(goods_data_dir)
    g.mkdir(parents=True, exist_ok=True)
    n = 0
    if not g.is_dir():
        return 0
    for child in g.iterdir():
        if child.is_file() and child.suffix.lower() == ".parquet":
            child.unlink()
            n += 1
    return n


def append_label_rows(
    path: Path,
    *,
    ts_utc: datetime.datetime,
    round_index: int,
    tag_order_best_first: list[str],
    tag_feature_hash: dict[str, int],
    prompt_sha256: str,
    model_name: str,
    extra: dict[str, object] | None = None,
) -> None:
    """Append one row per location for a successful ranking (rank 1 = best in prompt)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rm = None
    st: int | None = None
    if extra:
        if "run_mode" in extra:
            rm = str(extra["run_mode"]) if extra["run_mode"] is not None else None
        if "stability_trial" in extra and extra["stability_trial"] is not None:
            st = int(extra["stability_trial"])
    rows: list[dict[str, object]] = []
    for rank, tag in enumerate(tag_order_best_first, start=1):
        rows.append(
            {
                "ts_utc": ts_utc,
                "round_index": round_index,
                "location_tag": tag,
                "rank_1_to_n": rank,
                "feature_hash": int(tag_feature_hash[tag]),
                "prompt_sha256": prompt_sha256,
                "model_name": model_name,
                "run_mode": rm,
                "stability_trial": st,
            }
        )
    new = pl.DataFrame(rows)
    if p.is_file() and p.stat().st_size > 0:
        old = pl.read_parquet(p)
        old, new = _align_pair_for_append(old, new)
        out = pl.concat([old, new], how="diagonal")
    else:
        out = new
    out.write_parquet(p)
