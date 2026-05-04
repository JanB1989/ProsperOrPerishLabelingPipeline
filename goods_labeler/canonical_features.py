"""One canonical ``location_tag`` per ``feature_hash`` for OpenSkill + legacy run normalization."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class FeatureCanonicalMaps:
    """
    All baseline ``location_tag`` -> hash, plus one fixed representative tag per hash
    (lexicographic min ``location_tag`` per ``feature_hash`` after sorting).
    """

    tag_to_hash: dict[str, int]
    hash_to_canonical_tag: dict[int, str]
    canonical_tags: tuple[str, ...]

    @property
    def canonical_tag_to_hash(self) -> dict[str, int]:
        return {t: h for h, t in self.hash_to_canonical_tag.items()}

    def normalize_ranking_tags(self, tags: list[str]) -> list[str] | None:
        """
        Map any baseline tags to canonical tags, dedupe by hash, preserve order.

        Returns ``None`` if any tag is unknown or fewer than two distinct hashes remain.
        """
        out: list[str] = []
        seen_h: set[int] = set()
        for t in tags:
            h = self.tag_to_hash.get(t)
            if h is None:
                return None
            c = self.hash_to_canonical_tag[h]
            if h in seen_h:
                continue
            seen_h.add(h)
            out.append(c)
        if len(out) < 2:
            return None
        return out


def feature_canonical_maps_from_frame(df: pl.DataFrame) -> FeatureCanonicalMaps:
    """Build maps from a frame with ``location_tag`` and ``feature_hash`` (full baseline)."""
    if "location_tag" not in df.columns or "feature_hash" not in df.columns:
        raise ValueError("expected location_tag and feature_hash on frame")
    tag_to_hash = {
        str(r["location_tag"]): int(r["feature_hash"])
        for r in df.select(["location_tag", "feature_hash"]).iter_rows(named=True)
    }
    df_sorted = df.sort("location_tag")
    agg = df_sorted.group_by("feature_hash", maintain_order=False).agg(
        pl.col("location_tag").first().alias("canonical_tag")
    )
    hash_to_canonical: dict[int, str] = {}
    for row in agg.iter_rows(named=True):
        hash_to_canonical[int(row["feature_hash"])] = str(row["canonical_tag"])
    if len(hash_to_canonical) != len({h for h in tag_to_hash.values()}):
        raise ValueError("feature_hash group count mismatch vs unique hashes in frame")
    canonical_tags = tuple(sorted(hash_to_canonical.values(), key=str))
    return FeatureCanonicalMaps(
        tag_to_hash=tag_to_hash,
        hash_to_canonical_tag=hash_to_canonical,
        canonical_tags=canonical_tags,
    )
