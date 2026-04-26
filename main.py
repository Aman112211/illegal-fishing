from __future__ import annotations

import json
import logging
import os

from dotenv import load_dotenv

from api import create_app


def _parse_bbox(value: str | None) -> list[list[list[float]]]:
    if not value:
        return [[[6.0, 68.0], [24.0, 97.0]]]

    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("AIS_BOUNDING_BOXES must be a JSON list")
    return parsed


def _parse_optional_bbox(value: str | None) -> list[list[list[float]]]:
    if not value:
        return []

    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("ILLEGAL_FISHING_ZONES must be a JSON list")
    return parsed


def _parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _parse_mmsi_filter(value: str | None) -> list[int]:
    if not value:
        return []

    output: list[int] = []
    for token in value.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        output.append(int(cleaned))
    return output


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)

load_dotenv()

api_key = os.getenv("AIS_API_KEY", "").strip()
if not api_key:
    raise RuntimeError("AIS_API_KEY is required")

bounding_boxes = _parse_bbox(os.getenv("AIS_BOUNDING_BOXES"))
mmsi_filter = _parse_mmsi_filter(os.getenv("AIS_FILTER_MMSI"))
detector_model_path = os.getenv("ILLEGAL_FISHING_MODEL_PATH")
# Threshold must be a float between 0.0 and 1.0 (scores are always capped at 1.0).
# A value of 0.70 means a vessel needs a 70% suspicion score to be flagged.
detector_threshold = float(os.getenv("ILLEGAL_FISHING_THRESHOLD", "0.70"))
suspicious_zones = _parse_optional_bbox(os.getenv("ILLEGAL_FISHING_ZONES"))
if not suspicious_zones:
    suspicious_zones = bounding_boxes
inactive_gap_seconds = _parse_float(os.getenv("ILLEGAL_FISHING_INACTIVE_GAP_SECONDS"), 1800.0)
near_zone_km = _parse_float(os.getenv("ILLEGAL_FISHING_NEAR_ZONE_KM"), 40.0)
heading_toward_zone_max_delta = _parse_float(os.getenv("ILLEGAL_FISHING_HEADING_MAX_DELTA_DEG"), 35.0)

app = create_app(
    api_key=api_key,
    bounding_boxes=bounding_boxes,
    detector_model_path=detector_model_path,
    detector_threshold=detector_threshold,
    suspicious_zones=suspicious_zones,
    inactive_gap_seconds=inactive_gap_seconds,
    near_zone_km=near_zone_km,
    heading_toward_zone_max_delta=heading_toward_zone_max_delta,
    filter_ship_mmsi=mmsi_filter,
)

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    app.run(host=host, port=port, debug=False, threaded=True)
