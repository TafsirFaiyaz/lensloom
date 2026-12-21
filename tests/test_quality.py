"""Unit tests for organizer.quality (Laplacian blur score and pHash burst groups)."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from organizer.quality import (
    assign_burst_groups,
    compute_blur_score,
    compute_phash,
    phash_distance,
)


def _make_sharp_image() -> Image.Image:
    img = Image.new("RGB", (256, 256), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    for x in range(0, 256, 16):
        for y in range(0, 256, 16):
            if (x // 16 + y // 16) % 2 == 0:
                draw.rectangle([x, y, x + 15, y + 15], fill=(20, 20, 20))
    return img


def test_sharp_vs_blurred_laplacian_score() -> None:
    sharp = _make_sharp_image()
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=6))

    sharp_score = compute_blur_score(sharp)
    blur_score = compute_blur_score(blurred)

    assert sharp_score > 500.0
    assert blur_score < 50.0
    assert sharp_score > blur_score * 10


def _make_scene_image_a() -> Image.Image:
    """Asymmetric high-contrast scene (sky + building + foreground)."""
    img = Image.new("RGB", (256, 256), color=(210, 230, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 150, 255, 255], fill=(35, 90, 45))
    draw.rectangle([20, 40, 115, 190], fill=(45, 45, 60))
    draw.ellipse([175, 25, 230, 80], fill=(250, 210, 40))
    for y in range(55, 175, 20):
        draw.rectangle([35, y, 55, y + 10], fill=(245, 240, 170))
        draw.rectangle([75, y, 95, y + 10], fill=(245, 240, 170))
    return img


def _make_scene_image_b() -> Image.Image:
    """Visually distinct scene (dark background + bright diagonal/right geometry)."""
    img = Image.new("RGB", (256, 256), color=(20, 20, 30))
    draw = ImageDraw.Draw(img)
    draw.polygon([(120, 10), (250, 240), (140, 240)], fill=(235, 90, 60))
    draw.ellipse([15, 140, 115, 240], fill=(240, 240, 240))
    draw.rectangle([10, 10, 90, 55], fill=(60, 200, 190))
    return img


def test_phash_and_burst_group_detection() -> None:
    base = _make_scene_image_a()
    # Slight brightness tweak simulates a rapid burst selfie
    arr = np.clip(np.asarray(base, dtype=np.int16) + 8, 0, 255).astype(np.uint8)
    burst_frame = Image.fromarray(arr)
    distinct = _make_scene_image_b()

    h1 = compute_phash(base)
    h2 = compute_phash(burst_frame)
    h3 = compute_phash(distinct)

    assert phash_distance(h1, h2) <= 4
    assert phash_distance(h1, h3) > 10

    records = [
        {"id": 1, "phash": h1, "taken_at": "2026-12-10T10:00:00"},
        {"id": 2, "phash": h2, "taken_at": "2026-12-10T10:00:03"},
        {"id": 3, "phash": h3, "taken_at": "2026-12-10T10:00:05"},
    ]
    groups = assign_burst_groups(records, max_hamming_distance=8, window_seconds=15)
    assert groups[1] is not None
    assert groups[1] == groups[2]
    assert groups[3] is None
