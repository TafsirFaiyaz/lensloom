"""Pure-math image quality (Laplacian blur) and perceptual-hash burst detection."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image


def compute_blur_score(image: Image.Image, *, max_dim: int = 1024) -> float:
    """Compute resolution-normalized Laplacian variance (higher = sharper).

    Downscales images whose longest side exceeds ``max_dim`` so blur thresholds
    remain consistent between 1 MP screenshots and 48 MP phone photos.
    """
    gray = image.convert("L")
    width, height = gray.size
    longest = max(width, height)
    if longest > max_dim and longest > 0:
        scale = max_dim / float(longest)
        gray = gray.resize(
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            Image.Resampling.BILINEAR,
        )

    arr = np.asarray(gray, dtype=np.uint8)
    variance = float(cv2.Laplacian(arr, cv2.CV_64F).var())
    return round(variance, 3)


def compute_phash(image: Image.Image) -> str:
    """Compute a 64-bit perceptual hash as a lowercase hex string."""
    return str(imagehash.phash(image))


def phash_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming distance between two 64-bit hex pHash strings."""
    int_a = int(hash_a, 16)
    int_b = int(hash_b, 16)
    return (int_a ^ int_b).bit_count()


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except ValueError:
        return None


def assign_burst_groups(
    records: list[dict[str, Any]],
    *,
    max_hamming_distance: int = 8,
    window_seconds: int = 15,
    strict_timeless_distance: int = 4,
) -> dict[int, str | None]:
    """Cluster visually near-identical burst photos via pHash + time proximity.

    Only groups with 2 or more images receive a non-null ``burst_group_id``
    (e.g. ``burst-0001``). Two images are linked if:
    - their pHash Hamming distance <= ``max_hamming_distance`` AND they were
      taken within ``window_seconds`` of each other, OR
    - their pHash Hamming distance <= ``strict_timeless_distance`` (near-dupe
      bursts where EXIF timestamps were stripped).
    """
    valid: list[tuple[int, str, float | None]] = []
    for rec in records:
        ph = rec.get("phash")
        if ph:
            valid.append((int(rec["id"]), str(ph), _parse_iso(rec.get("taken_at"))))

    result: dict[int, str | None] = {int(rec["id"]): None for rec in records}
    n = len(valid)
    if n < 2:
        return result

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    # Pre-decode hex strings to integers once for fast pairwise bit_count().
    hashes = [int(item[1], 16) for item in valid]
    times = [item[2] for item in valid]

    for i in range(n):
        hi = hashes[i]
        ti = times[i]
        for j in range(i + 1, n):
            dist = (hi ^ hashes[j]).bit_count()
            if dist > max_hamming_distance:
                continue
            tj = times[j]
            within_window = (
                ti is not None and tj is not None and abs(ti - tj) <= window_seconds
            )
            if within_window or dist <= strict_timeless_distance:
                union(i, j)

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        components[find(idx)].append(valid[idx][0])

    group_counter = 0
    for root in sorted(components.keys()):
        members = sorted(components[root])
        if len(members) >= 2:
            group_counter += 1
            group_id = f"burst-{group_counter:04d}"
            for image_id in members:
                result[image_id] = group_id

    return result
