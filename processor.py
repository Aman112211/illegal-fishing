from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

POSITION_MESSAGE_KEYS = [
    "PositionReport",
    "PositionReportClassA",
    "PositionReportClassB",
    "StandardClassBPositionReport",
    "ExtendedClassBPositionReport",
    "LongRangeAisBroadcastMessage",
]


def _to_float(value: Any) -> float | None:
    try:
        numeric = float(value)
        return numeric
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _iso_to_epoch(value: str | None) -> tuple[str, float]:
    if not value:
        now = datetime.now(timezone.utc)
        return now.isoformat(), now.timestamp()

    normalized = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.isoformat(), parsed.timestamp()
    except ValueError:
        now = datetime.now(timezone.utc)
        return now.isoformat(), now.timestamp()


def _get_nested(data: dict[str, Any], path: list[str]) -> Any:
    current: Any = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def extract_position_update(message: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    msg_type = message.get("MessageType")
    message_root = message.get("Message") or {}

    if msg_type is None and isinstance(message_root, dict) and len(message_root) == 1:
        msg_type = next(iter(message_root.keys()))

    report = None
    if isinstance(message_root, dict):
        if msg_type in POSITION_MESSAGE_KEYS:
            report = message_root.get(msg_type)
        if not isinstance(report, dict):
            for key in POSITION_MESSAGE_KEYS:
                candidate = message_root.get(key)
                if isinstance(candidate, dict):
                    report = candidate
                    break

    if not isinstance(report, dict):
        return None

    metadata = message.get("MetaData") if isinstance(message.get("MetaData"), dict) else {}

    mmsi = _to_int(metadata.get("MMSI") or report.get("UserID") or report.get("MMSI"))
    latitude = _to_float(report.get("Latitude") or report.get("Lat") or report.get("latitude"))
    longitude = _to_float(report.get("Longitude") or report.get("Lon") or report.get("longitude"))

    if mmsi is None or latitude is None or longitude is None:
        return None

    speed = _to_float(report.get("Sog") or report.get("SOG") or report.get("SpeedOverGround"))
    heading = _to_float(report.get("TrueHeading") or report.get("Cog") or report.get("COG"))

    timestamp_iso, timestamp_epoch = _iso_to_epoch(
        metadata.get("time_utc")
        or metadata.get("Timestamp")
        or report.get("Timestamp")
        or _get_nested(message, ["MetaData", "time_utc"])
    )

    vessel_name = metadata.get("ShipName") or metadata.get("VesselName")

    return mmsi, {
        "mmsi": mmsi,
        "lat": latitude,
        "lon": longitude,
        "speed": speed,
        "heading": heading,
        "last_updated": timestamp_iso,
        "last_updated_epoch": timestamp_epoch,
        "vessel_name": vessel_name,
    }


def extract_error_message(message: dict[str, Any]) -> str | None:
    if not isinstance(message, dict):
        return None

    possible = [
        message.get("Error"),
        message.get("error"),
        message.get("Message", {}).get("Error") if isinstance(message.get("Message"), dict) else None,
        message.get("message"),
    ]

    for item in possible:
        if isinstance(item, str) and item.strip():
            return item.strip()

    return None
