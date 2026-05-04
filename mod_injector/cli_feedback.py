"""Minimal CLI banners (optional use from ``python -m mod_injector``)."""

from __future__ import annotations


def banner(title: str) -> None:
    print(title)
    print("=" * min(72, max(len(title), 4)))


def subbanner(title: str) -> None:
    print(title)
    print("-" * min(72, max(len(title), 4)))


def kv(rows: list[tuple[str, str]]) -> None:
    w = max((len(a) for a, _ in rows), default=0)
    for a, b in rows:
        print(f"  {a:<{w}}  {b}")


def phase(n: int, total: int, title: str) -> None:
    print(f"[{n}/{total}] {title}")


def bullet(text: str) -> None:
    print(f"  - {text}")


def done_summary(rows: list[tuple[str, str]]) -> None:
    subbanner("Done")
    kv(rows)
