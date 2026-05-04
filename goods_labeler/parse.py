"""Parse model JSON ranking (permutation of 1..N)."""

from __future__ import annotations

import json
import re
from typing import Any

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_object_slice(text: str) -> str | None:
    t = text.strip()
    m = _JSON_BLOCK.search(t)
    if m:
        return m.group(1)
    d = t.rfind("}")
    if d < 0:
        return None
    depth = 0
    for s in range(d, -1, -1):
        if t[s] == "}":
            depth += 1
        elif t[s] == "{":
            depth -= 1
            if depth == 0:
                return t[s : d + 1]
    return None


def parse_ranking_json(assistant: str) -> tuple[list[int] | None, str | None]:
    """
    Return (permutation, error). Permutation: line numbers 1..N, best-first in the task sense.
    """
    raw = (assistant or "").strip()
    if not raw:
        return None, "empty response"
    blob = _extract_object_slice(raw)
    if not blob:
        return None, "no json object in response"
    try:
        obj: Any = json.loads(blob)
    except json.JSONDecodeError as e:
        return None, f"json decode: {e}"
    if not isinstance(obj, dict):
        return None, "json root is not an object"
    rnk = obj.get("ranking")
    if rnk is None:
        return None, "missing ranking"
    if not isinstance(rnk, list):
        return None, "ranking is not a list"
    out: list[int] = []
    for x in rnk:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            return None, f"non-int in ranking: {x!r}"
    return out, None


def ranking_to_tag_order(perm: list[int], n: int, shuffled_tags: list[str]) -> list[str] | None:
    """Map permutation of line numbers (best first) to location tags in that order."""
    if len(perm) != n or len(shuffled_tags) != n:
        return None
    want = set(range(1, n + 1))
    if set(perm) != want:
        return None
    return [shuffled_tags[i - 1] for i in perm]
