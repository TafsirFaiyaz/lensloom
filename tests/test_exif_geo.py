"""Unit tests for organizer.exif_geo (EXIF, offline reverse_geocoder, events)."""

from pathlib import Path

import pytest
from PIL import Image

from organizer.exif_geo import (
    TAG_DATETIME_ORIGINAL,
    TAG_GPS_IFD,
    cluster_events,
    extract_exif_metadata,
    haversine_km,
    inherit_missing_locations,
    reverse_geocode_offline,
)


def _save_jpeg_with_exif(
    path: Path,
    *,
    dt_str: str | None = None,
    gps_lat_dms: tuple[float, float, float] | None = None,
    gps_lat_ref: str = "N",
    gps_lon_dms: tuple[float, float, float] | None = None,
    gps_lon_ref: str = "E",
) -> None:
    img = Image.new("RGB", (64, 64), color=(120, 150, 180))
    exif = Image.Exif()
    if dt_str is not None:
        exif[TAG_DATETIME_ORIGINAL] = dt_str
    if gps_lat_dms is not None and gps_lon_dms is not None:
        exif[TAG_GPS_IFD] = {
            1: gps_lat_ref,
            2: gps_lat_dms,
            3: gps_lon_ref,
            4: gps_lon_dms,
        }
    img.save(path, format="JPEG", exif=exif)


def test_extract_exif_datetime_and_gps(tmp_path: Path) -> None:
    photo = tmp_path / "coxs_bazar.jpg"
    # Cox's Bazar ~ 21°25'38" N, 92°00'21" E
    _save_jpeg_with_exif(
        photo,
        dt_str="2026:12:10 16:30:00",
        gps_lat_dms=(21.0, 25.0, 38.0),
        gps_lat_ref="N",
        gps_lon_dms=(92.0, 0.0, 21.0),
        gps_lon_ref="E",
    )

    with Image.open(photo) as img:
        meta = extract_exif_metadata(img, photo)

    assert meta.timestamp_source == "exif"
    assert meta.taken_at == "2026-12-10T16:30:00"
    assert meta.year_month == "2026-12"
    assert meta.gps_lat == pytest.approx(21.427222, abs=1e-4)
    assert meta.gps_lon == pytest.approx(92.005833, abs=1e-4)


def test_extract_exif_falls_back_to_mtime_and_handles_southern_western_gps(tmp_path: Path) -> None:
    plain = tmp_path / "whatsapp_stripped.png"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(plain)

    with Image.open(plain) as img:
        meta = extract_exif_metadata(img, plain)
    assert meta.timestamp_source == "mtime"
    assert meta.gps_lat is None
    assert meta.gps_lon is None

    rio = tmp_path / "rio.jpg"
    _save_jpeg_with_exif(
        rio,
        dt_str="0000:00:00 00:00:00",  # malformed camera date -> must fall back to mtime
        gps_lat_dms=(22.0, 54.0, 24.0),
        gps_lat_ref="S",
        gps_lon_dms=(43.0, 10.0, 22.0),
        gps_lon_ref="W",
    )
    with Image.open(rio) as img:
        rio_meta = extract_exif_metadata(img, rio)
    assert rio_meta.timestamp_source == "mtime"
    assert rio_meta.gps_lat is not None and rio_meta.gps_lat < -22.0
    assert rio_meta.gps_lon is not None and rio_meta.gps_lon < -43.0


def test_offline_reverse_geocoder_resolves_cities() -> None:
    coords = [
        (21.4272, 92.0058),  # Cox's Bazar, Bangladesh
        (51.5074, -0.1278),  # London, United Kingdom
    ]
    resolved = reverse_geocode_offline(coords)
    assert len(resolved) == 2
    assert resolved[0][0] == "Bangladesh"
    assert "Cox" in resolved[0][1]
    assert resolved[1][0] == "United Kingdom"
    assert "London" in resolved[1][1]


def test_location_inheritance_within_30_minutes_only() -> None:
    records = [
        {
            "id": 1,
            "taken_at": "2026-12-10T16:00:00",
            "location_country": "Bangladesh",
            "location_city": "Cox's Bazar",
            "location_source": "exif",
        },
        {
            "id": 2,
            "taken_at": "2026-12-10T16:20:00",  # +20 min -> inherit
            "location_country": "Unknown",
            "location_city": "Unknown",
            "location_source": "none",
        },
        {
            "id": 3,
            "taken_at": "2026-12-10T18:00:00",  # +120 min -> must NOT inherit
            "location_country": "Unknown",
            "location_city": "Unknown",
            "location_source": "none",
        },
    ]

    updates = inherit_missing_locations(records, max_delta_minutes=30)
    assert 2 in updates
    assert updates[2] == ("Bangladesh", "Cox's Bazar", "inherited")
    assert 3 not in updates
    assert 1 not in updates


def test_cluster_events_splits_by_time_and_distance() -> None:
    assert haversine_km(23.8103, 90.4125, 21.4272, 92.0058) > 250.0

    records = [
        # Trip 1: Cox's Bazar morning
        {
            "id": 1,
            "taken_at": "2026-12-10T09:00:00",
            "gps_lat": 21.4272,
            "gps_lon": 92.0058,
            "location_city": "Cox's Bazar",
        },
        {
            "id": 2,
            "taken_at": "2026-12-10T11:30:00",
            "gps_lat": 21.4300,
            "gps_lon": 92.0100,
            "location_city": "Cox's Bazar",
        },
        # Trip 2: Flew to Dhaka 3 hours later (>50 km distance jump -> new event!)
        {
            "id": 3,
            "taken_at": "2026-12-10T14:30:00",
            "gps_lat": 23.8103,
            "gps_lon": 90.4125,
            "location_city": "Dhaka",
        },
        # Trip 3: Second Cox's Bazar visit 5 days later (>6h gap -> distinct label with #2)
        {
            "id": 4,
            "taken_at": "2026-12-15T10:00:00",
            "gps_lat": 21.4272,
            "gps_lon": 92.0058,
            "location_city": "Cox's Bazar",
        },
    ]

    events = cluster_events(records, gap_hours=6.0, distance_km=50.0)
    assert events[1] == "2026-12 · Cox's Bazar"
    assert events[2] == events[1]
    assert events[3] == "2026-12 · Dhaka"
    assert events[4] == "2026-12 · Cox's Bazar (#2)"
