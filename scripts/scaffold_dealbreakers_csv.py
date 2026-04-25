from __future__ import annotations

import argparse
from pathlib import Path

from feature_generation.dealbreaker_csv import sync_dealbreaker_csv


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create/update a per-good dealbreaker CSV table."
    )
    parser.add_argument("config", type=Path, help="Path to GoodsEvaluator/<good>/config.yaml")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Optional CSV output path")
    args = parser.parse_args()
    result = sync_dealbreaker_csv(args.config, output=args.output)
    print(result.path)
    if result.added_columns:
        print("added:", ", ".join(result.added_columns))
    if result.removed_columns:
        print("removed:", ", ".join(result.removed_columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
