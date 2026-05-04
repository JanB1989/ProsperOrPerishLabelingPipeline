"""Print labeling run result(s) as JSON to stdout (same as ``python -m goods_labeler``)."""

from __future__ import annotations

import json
from typing import Any


def _json_serializable_value(v: object) -> object:
    if hasattr(v, "isoformat"):
        return v.isoformat()  # type: ignore[no-any-return]
    if isinstance(v, (list, dict, str, int, float, bool, type(None))):
        return v
    return str(v)


def print_result_row(out: dict[str, Any]) -> None:
    """Print a single result row as indented JSON."""
    print(
        json.dumps(
            {k: _json_serializable_value(v) for k, v in out.items()},
            indent=2,
            default=str,
        )
    )


def print_run_out(
    out: dict[str, Any] | list[dict[str, Any]],
) -> None:
    """
    Print the return value of a labeling run (one dict, or a list for ``--stability``)
    like :mod:`goods_labeler.__main__`.
    """
    if isinstance(out, list):
        for i, r in enumerate(out):
            print(f"--- result {i} ---")
            print_result_row(r)
            print()
    else:
        print_result_row(out)
