"""Offline EXIF timestamp/GPS extraction, reverse geocoding, and event clustering.

100% offline: uses Pillow EXIF parsing and ``reverse_geocoder`` in single-threaded
mode (``mode=1``) so Windows never spawns broken multiprocessing worker pools.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

# Lightweight offline ISO-3166 alpha-2 -> country display name map for common regions.
# Falls back cleanly to the ISO-2 code if a smaller territory is not listed.
ISO2_TO_COUNTRY: dict[str, str] = {
    "AE": "United Arab Emirates",
    "AR": "Argentina",
    "AT": "Austria",
    "AU": "Australia",
    "BD": "Bangladesh",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "BH": "Bahrain",
    "BR": "Brazil",
    "BT": "Bhutan",
    "CA": "Canada",
    "CH": "Switzerland",
    "CL": "Chile",
    "CN": "China",
    "CO": "Colombia",
    "CZ": "Czechia",
    "DE": "Germany",
    "DK": "Denmark",
    "EG": "Egypt",
    "ES": "Spain",
    "FI": "Finland",
    "FR": "France",
    "GB": "United Kingdom",
    "GR": "Greece",
    "HK": "Hong Kong",
    "HU": "Hungary",
    "ID": "Indonesia",
    "IE": "Ireland",
    "IL": "Israel",
    "IN": "India",
    "IQ": "Iraq",
    "IR": "Iran",
    "IS": "Iceland",
    "IT": "Italy",
    "JO": "Jordan",
    "JP": "Japan",
    "KE": "Kenya",
    "KH": "Cambodia",
    "KR": "South Korea",
    "KW": "Kuwait",
    "LK": "Sri Lanka",
    "MA": "Morocco",
    "MM": "Myanmar",
    "MV": "Maldives",
    "MX": "Mexico",
    "MY": "Malaysia",
    "NG": "Nigeria",
    "NL": "Netherlands",
    "NO": "Norway",
    "NP": "Nepal",
    "NZ": "New Zealand",
    "OM": "Oman",
    "PE": "Peru",
    "PH": "Philippines",
    "PK": "Pakistan",
    "PL": "Poland",
    "PT": "Portugal",
    "QA": "Qatar",
    "RO": "Romania",
    "RU": "Russia",
    "SA": "Saudi Arabia",
    "SE": "Sweden",
    "SG": "Singapore",
    "TH": "Thailand",
    "TR": "Turkey",
    "TW": "Taiwan",
    "UA": "Ukraine",
    "US": "United States",
    "VN": "Vietnam",
    "ZA": "South Africa",
}

TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME_DIGITIZED = 36868
TAG_DATETIME = 306
TAG_GPS_IFD = 34853

_GPS_TAG_NAMES: dict[int, str] = ExifTags.GPSTAGS


@dataclass(frozen=True)
class ExifMetadata:
    taken_at: str
    timestamp_source: str  # "exif" | "mtime"
    year_month: str
    gps_lat: float | None
    gps_lon: float | None


def _to_float(value: Any) -> float:
    """Convert Pillow IFDRational, tuple (num, den), int, or float to float."""
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        return float(num) / float(den) if den else 0.0
    return float(value)


def _dms_to_decimal(dms: Any, ref: str | bytes | None) -> float | None:
    try:
        if len(dms) != 3:
            return None
        deg = _to_float(dms[0])
        minutes = _to_float(dms[1])
        seconds = _to_float(dms[2])
        decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
        if isinstance(ref, bytes):
            ref_str = ref.decode("ascii", errors="ignore").strip().upper()
        else:
            ref_str = str(ref or "").strip().upper()
        if ref_str in {"S", "W"}:
            decimal = -abs(decimal)
        if not math.isfinite(decimal):
            return None
        return decimal
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def parse_exif_datetime(raw: Any) -> datetime | None:
    """Parse standard EXIF timestamp ``YYYY:MM:DD HH:MM:SS`` safely."""
    if not raw:
        return None
    if isinstance(raw, bytes):
        text = raw.decode("ascii", errors="ignore").strip("\x00 ").strip()
    else:
        text = str(raw).strip("\x00 ").strip()

    if not text or text.startswith("0000:00:00"):
        return None

    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def extract_exif_metadata(image: Image.Image, file_path: Path) -> ExifMetadata:
    """Extract timestamp (EXIF -> mtime fallback) and GPS (lat, lon) from an image."""
    exif = image.getexif()
    taken_dt: datetime | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None

    if exif:
        # Check Exif sub-IFD first for DateTimeOriginal / DateTimeDigitized.
        exif_sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        for candidate in (
            exif_sub.get(TAG_DATETIME_ORIGINAL) if isinstance(exif_sub, dict) else None,
            exif.get(TAG_DATETIME_ORIGINAL),
            exif_sub.get(TAG_DATETIME_DIGITIZED) if isinstance(exif_sub, dict) else None,
            exif.get(TAG_DATETIME_DIGITIZED),
            exif.get(TAG_DATETIME),
        ):
            parsed = parse_exif_datetime(candidate)
            if parsed is not None:
                taken_dt = parsed
                break

        # Extract GPS IFD.
        gps_ifd = exif.get_ifd(TAG_GPS_IFD) if hasattr(exif, "get_ifd") else exif.get(TAG_GPS_IFD)
        if isinstance(gps_ifd, dict) and gps_ifd:
            named_gps = {_GPS_TAG_NAMES.get(k, str(k)): v for k, v in gps_ifd.items()}
            lat_dms = named_gps.get("GPSLatitude")
            lat_ref = named_gps.get("GPSLatitudeRef")
            lon_dms = named_gps.get("GPSLongitude")
            lon_ref = named_gps.get("GPSLongitudeRef")
            if lat_dms is not None and lon_dms is not None:
                lat = _dms_to_decimal(lat_dms, lat_ref)
                lon = _dms_to_decimal(lon_dms, lon_ref)
                if (
                    lat is not None
                    and lon is not None
                    and -90.0 <= lat <= 90.0
                    and -180.0 <= lon <= 180.0
                    and not (lat == 0.0 and lon == 0.0)
                ):
                    gps_lat = round(lat, 6)
                    gps_lon = round(lon, 6)

    if taken_dt is not None:
        timestamp_source = "exif"
    else:
        mtime = file_path.stat().st_mtime
        taken_dt = datetime.fromtimestamp(mtime, tz=timezone.utc).replace(tzinfo=None)
        timestamp_source = "mtime"

    return ExifMetadata(
        taken_at=taken_dt.isoformat(timespec="seconds"),
        timestamp_source=timestamp_source,
        year_month=taken_dt.strftime("%Y-%m"),
        gps_lat=gps_lat,
        gps_lon=gps_lon,
    )


def reverse_geocode_offline(
    coords: list[tuple[float, float]],
) -> list[tuple[str, str]]:
    """Reverse-geocode ``(lat, lon)`` pairs 100% offline using ``reverse_geocoder``.

    Returns a list of ``(country_name, city_name)`` matching ``coords`` order.
    Always runs with ``mode=1`` (single-threaded) for Windows compatibility.
    """
    if not coords:
        return []

    import reverse_geocoder as rg

    results = rg.search(coords, mode=1)
    resolved: list[tuple[str, str]] = []
    for item in results:
        cc = str(item.get("cc") or "").upper()
        country = ISO2_TO_COUNTRY.get(cc, cc or "Unknown")
        city = str(item.get("name") or "").strip() or "Unknown"
        resolved.append((country, city))
    return resolved


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    earth_radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * earth_radius_km * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def inherit_missing_locations(
    records: list[dict[str, Any]],
    *,
    max_delta_minutes: int = 30,
) -> dict[int, tuple[str, str, str]]:
    """Infer location for EXIF-stripped photos within ``max_delta_minutes`` of a geotagged photo.

    Returns ``{image_id: (country, city, location_source)}`` for rows whose
    location should be updated. Never invents cities when no nearby geotagged
    anchor exists.
    """
    anchors: list[tuple[float, str, str]] = []
    for rec in records:
        if (
            rec.get("location_source") == "exif"
            and rec.get("location_city")
            and rec.get("location_city") != "Unknown"
        ):
            dt = _parse_iso(rec.get("taken_at"))
            if dt is not None:
                anchors.append(
                    (
                        dt.timestamp(),
                        str(rec.get("location_country") or "Unknown"),
                        str(rec.get("location_city") or "Unknown"),
                    )
                )

    if not anchors:
        return {}

    anchors.sort(key=lambda item: item[0])
    max_delta_sec = max_delta_minutes * 60.0
    updates: dict[int, tuple[str, str, str]] = {}

    for rec in records:
        if rec.get("location_source") == "exif" and rec.get("location_city") != "Unknown":
            continue
        dt = _parse_iso(rec.get("taken_at"))
        if dt is None:
            continue
        ts = dt.timestamp()

        # Binary search nearest anchor by timestamp.
        lo, hi = 0, len(anchors) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if anchors[mid][0] < ts:
                lo = mid + 1
            else:
                hi = mid

        best_anchor: tuple[float, str, str] | None = None
        best_diff = float("inf")
        for idx in (lo - 1, lo, lo + 1):
            if 0 <= idx < len(anchors):
                diff = abs(anchors[idx][0] - ts)
                if diff < best_diff:
                    best_diff = diff
                    best_anchor = anchors[idx]

        if best_anchor is not None and best_diff <= max_delta_sec:
            updates[int(rec["id"])] = (best_anchor[1], best_anchor[2], "inherited")

    return updates


def cluster_events(
    records: list[dict[str, Any]],
    *,
    gap_hours: float = 6.0,
    distance_km: float = 50.0,
) -> dict[int, str]:
    """Group chronologically ordered photos into Auto-Trip/Event clusters.

    Produces human-readable ``event_id`` strings like ``2026-12 · Cox's Bazar``.
    """
    timed: list[tuple[datetime, dict[str, Any]]] = []
    for rec in records:
        dt = _parse_iso(rec.get("taken_at"))
        if dt is not None:
            timed.append((dt, rec))

    if not timed:
        return {}

    timed.sort(key=lambda pair: (pair[0], int(pair[1]["id"])))

    gap_seconds = gap_hours * 3600.0
    clusters: list[list[tuple[datetime, dict[str, Any]]]] = [[timed[0]]]

    for dt, rec in timed[1:]:
        prev_dt, prev_rec = clusters[-1][-1]
        delta_sec = (dt - prev_dt).total_seconds()

        split = delta_sec > gap_seconds
        if not split:
            lat1, lon1 = prev_rec.get("gps_lat"), prev_rec.get("gps_lon")
            lat2, lon2 = rec.get("gps_lat"), rec.get("gps_lon")
            if (
                lat1 is not None
                and lon1 is not None
                and lat2 is not None
                and lon2 is not None
                and haversine_km(float(lat1), float(lon1), float(lat2), float(lon2)) > distance_km
            ):
                split = True

        if not split and delta_sec > 3600.0:
            prev_city = str(prev_rec.get("location_city") or "Unknown")
            curr_city = str(rec.get("location_city") or "Unknown")
            if prev_city != "Unknown" and curr_city != "Unknown" and prev_city != curr_city:
                split = True

        if split:
            clusters.append([(dt, rec)])
        else:
            clusters[-1].append((dt, rec))

    # Build readable, collision-free event IDs.
    base_label_counts: Counter[str] = Counter()
    cluster_labels: list[str] = []

    for cluster in clusters:
        first_dt = cluster[0][0]
        known_cities = [
            str(r.get("location_city"))
            for _, r in cluster
            if r.get("location_city") and r.get("location_city") != "Unknown"
        ]
        if known_cities:
            primary_city = Counter(known_cities).most_common(1)[0][0]
            base = f"{first_dt.strftime('%Y-%m')} · {primary_city}"
        else:
            base = f"{first_dt.strftime('%Y-%m-%d')} · Unknown"

        base_label_counts[base] += 1
        if base_label_counts[base] == 1:
            cluster_labels.append(base)
        else:
            cluster_labels.append(f"{base} (#{base_label_counts[base]})")

    assignments: dict[int, str] = {}
    for label, cluster in zip(cluster_labels, clusters):
        for _, rec in cluster:
            assignments[int(rec["id"])] = label

    return assignments
