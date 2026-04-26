from __future__ import annotations

import math
import os
import pickle
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any


@dataclass
class DetectionResult:
    flagged: bool
    score: float
    reasons: list[str]
    model_name: str


def _safe_float(value: Any) -> float | None:
    try:
        numeric = float(value)
        if math.isfinite(numeric):
            return numeric
        return None
    except (TypeError, ValueError):
        return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def _heading_delta(a: float, b: float) -> float:
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


class IllegalFishingDetector:
    HIGH_RISK_FLAGS = {"PAN", "LBR", "MHL", "BLZ", "VUT", "TGO", "COM", "KIR", "PLW", "SLE", "GIN", "GNB"}

    def __init__(
        self,
        model_path: str | None = None,
        history_size: int = 30,
        flag_threshold: float = 0.81,
        suspicious_zones: list[list[list[float]]] | None = None,
        inactive_gap_seconds: float = 1800.0,
        near_zone_km: float = 40.0,
        heading_toward_zone_max_delta: float = 35.0,
    ) -> None:
        self._history: dict[int, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=history_size))
        self._flag_threshold = flag_threshold
        self._model = None
        self._model_name = "heuristic-v1"
        self._last_seen: dict[int, dict[str, float | None]] = {}
        self._suspicious_zones = suspicious_zones or []
        self._inactive_gap_seconds = max(inactive_gap_seconds, 60.0)
        self._near_zone_km = max(near_zone_km, 1.0)
        self._heading_toward_zone_max_delta = max(min(heading_toward_zone_max_delta, 180.0), 5.0)

        if model_path:
            self._try_load_model(model_path)

    def _nearest_zone_center(self, lat: float, lon: float) -> tuple[float, float] | None:
        if not self._suspicious_zones:
            return None

        nearest: tuple[float, float] | None = None
        nearest_distance = float("inf")

        for zone in self._suspicious_zones:
            if len(zone) != 2:
                continue
            top_left, bottom_right = zone
            if len(top_left) != 2 or len(bottom_right) != 2:
                continue

            center_lat = (float(top_left[0]) + float(bottom_right[0])) / 2.0
            center_lon = (float(top_left[1]) + float(bottom_right[1])) / 2.0
            distance = _haversine_km(lat, lon, center_lat, center_lon)
            if distance < nearest_distance:
                nearest_distance = distance
                nearest = (center_lat, center_lon)

        return nearest

    def _bearing_degrees(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        p1 = math.radians(lat1)
        p2 = math.radians(lat2)
        delta_lon = math.radians(lon2 - lon1)
        y = math.sin(delta_lon) * math.cos(p2)
        x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(delta_lon)
        return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

    def _inactive_reappearance_score(self, mmsi: int, update: dict[str, Any]) -> tuple[float, list[str]]:
        lat = _safe_float(update.get("lat"))
        lon = _safe_float(update.get("lon"))
        heading = _safe_float(update.get("heading"))
        now_epoch = _safe_float(update.get("last_updated_epoch"))
        if lat is None or lon is None or now_epoch is None:
            return 0.0, []

        score_boost = 0.0
        reasons: list[str] = []
        last = self._last_seen.get(mmsi)

        if last is not None:
            prev_epoch = _safe_float(last.get("epoch"))
            prev_lat = _safe_float(last.get("lat"))
            prev_lon = _safe_float(last.get("lon"))
            prev_heading = _safe_float(last.get("heading"))

            if prev_epoch is not None and prev_lat is not None and prev_lon is not None:
                gap_seconds = now_epoch - prev_epoch
                if gap_seconds >= self._inactive_gap_seconds:
                    zone_center = self._nearest_zone_center(prev_lat, prev_lon)
                    if zone_center is not None:
                        zone_lat, zone_lon = zone_center
                        near_zone = _haversine_km(prev_lat, prev_lon, zone_lat, zone_lon) <= self._near_zone_km
                        heading_to_use = prev_heading if prev_heading is not None else heading
                        toward_zone = False
                        if heading_to_use is not None:
                            zone_bearing = self._bearing_degrees(prev_lat, prev_lon, zone_lat, zone_lon)
                            toward_zone = _heading_delta(heading_to_use, zone_bearing) <= self._heading_toward_zone_max_delta

                        if near_zone:
                            reasons.append("long-ais-gap-near-risk-zone")
                        if toward_zone:
                            reasons.append("long-ais-gap-heading-toward-risk-zone")
                        if reasons:
                            gap_hours = gap_seconds / 3600.0
                            if gap_hours >= 2.0:
                                reasons.append("extended-dark-activity-window")
                            score_boost = min(0.42, 0.18 + (gap_hours * 0.06))

        self._last_seen[mmsi] = {
            "epoch": now_epoch,
            "lat": lat,
            "lon": lon,
            "heading": heading,
        }

        return score_boost, reasons

    @property
    def model_name(self) -> str:
        return self._model_name

    def _try_load_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            return

        try:
            with open(model_path, "rb") as f:
                self._model = pickle.load(f)
            self._model_name = f"pickle:{os.path.basename(model_path)}"
        except Exception:
            self._model = None
            self._model_name = "heuristic-v1"

    def _features_from_history(self, mmsi: int, update: dict[str, Any]) -> dict[str, float]:
        history = self._history[mmsi]
        history.append(
            {
                "lat": update.get("lat"),
                "lon": update.get("lon"),
                "speed": _safe_float(update.get("speed")),
                "heading": _safe_float(update.get("heading")),
            }
        )

        entries = [item for item in history if _safe_float(item.get("lat")) is not None and _safe_float(item.get("lon")) is not None]

        if not entries:
            return {
                "mean_speed": 0.0,
                "turn_rate": 0.0,
                "radius_km": 999.0,
                "coverage_count": 0.0,
            }

        lats = [float(item["lat"]) for item in entries]
        lons = [float(item["lon"]) for item in entries]
        center_lat = sum(lats) / len(lats)
        center_lon = sum(lons) / len(lons)

        max_radius = 0.0
        for lat, lon in zip(lats, lons):
            max_radius = max(max_radius, _haversine_km(center_lat, center_lon, lat, lon))

        speeds = [item["speed"] for item in entries if item.get("speed") is not None]
        mean_speed = sum(speeds) / len(speeds) if speeds else 0.0

        headings = [item["heading"] for item in entries if item.get("heading") is not None]
        turn_deltas = []
        for i in range(1, len(headings)):
            turn_deltas.append(_heading_delta(headings[i - 1], headings[i]))
        turn_rate = sum(turn_deltas) / len(turn_deltas) if turn_deltas else 0.0

        return {
            "mean_speed": mean_speed,
            "turn_rate": turn_rate,
            "radius_km": max_radius,
            "coverage_count": float(len(entries)),
        }

    def _heuristic_score(self, features: dict[str, float]) -> tuple[float, list[str]]:
        reasons: list[str] = []

        mean_speed = features["mean_speed"]
        turn_rate = features["turn_rate"]
        radius_km = features["radius_km"]
        coverage_count = features["coverage_count"]

        if coverage_count < 4:
            if mean_speed <= 2.5:
                reasons.append("very-low-speed")
                if coverage_count >= 2:
                    reasons.append("short-track-loitering")
                return 0.5, reasons
            return 0.15, reasons

        slow_factor = 1.0 if mean_speed < 4.5 else max(0.0, 1 - (mean_speed - 4.5) / 6.0)
        loiter_factor = 1.0 if radius_km < 2.0 else max(0.0, 1 - (radius_km - 2.0) / 8.0)
        turn_factor = min(turn_rate / 70.0, 1.0)

        score = 0.45 * slow_factor + 0.35 * loiter_factor + 0.20 * turn_factor

        if slow_factor > 0.75:
            reasons.append("sustained-low-speed")
        if loiter_factor > 0.75:
            reasons.append("repeated-loitering-pattern")
        if turn_factor > 0.6:
            reasons.append("frequent-heading-changes")

        return score, reasons

    def _extract_gfw_data(self, update: dict[str, Any]) -> dict[str, Any] | None:
        gfw_keys = [
            "gfw_iuu_listed",
            "gfw_ais_gap_count",
            "gfw_fishing_mpa_count",
            "gfw_unauthorized_count",
            "gfw_encounter_count",
            "gfw_loitering_count",
            "gfw_dark_vessel_nearby",
            "gfw_ais_coverage",
            "gfw_flag",
        ]
        if not any(key in update for key in gfw_keys):
            return None
        return {key: update.get(key) for key in gfw_keys}

    def calculate_gfw_risk_score(self, gfw_data: dict[str, Any]) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []

        iuu_listed = bool(gfw_data.get("gfw_iuu_listed"))
        ais_gap_count = int(gfw_data.get("gfw_ais_gap_count") or 0)
        fishing_in_mpa_count = int(gfw_data.get("gfw_fishing_mpa_count") or 0)
        fishing_unauthorized_count = int(gfw_data.get("gfw_unauthorized_count") or 0)
        encounter_count = int(gfw_data.get("gfw_encounter_count") or 0)
        loitering_count = int(gfw_data.get("gfw_loitering_count") or 0)
        dark_vessel_nearby = bool(gfw_data.get("gfw_dark_vessel_nearby"))
        ais_coverage = _safe_float(gfw_data.get("gfw_ais_coverage"))
        flag = str(gfw_data.get("gfw_flag") or "").upper()

        if iuu_listed:
            score += 0.40
            reasons.append("iuu-vessel-blacklisted")

        if ais_gap_count > 5:
            score += 0.20
        elif ais_gap_count >= 1:
            score += 0.10
        if ais_gap_count > 3:
            reasons.append("ais-deliberately-disabled")

        if fishing_in_mpa_count > 0:
            score += 0.20
            reasons.append("fishing-in-protected-area")

        if fishing_unauthorized_count > 0:
            score += 0.15
            reasons.append("unauthorized-rfmo-fishing")

        if encounter_count > 3:
            score += 0.10
        if encounter_count > 2:
            reasons.append("suspected-transshipment")

        if loitering_count > 2:
            score += 0.10

        if dark_vessel_nearby:
            score += 0.15
            reasons.append("dark-vessel-proximity")

        if ais_coverage is not None and ais_coverage < 50.0:
            score += 0.10
            reasons.append("poor-ais-coverage")

        if flag in self.HIGH_RISK_FLAGS:
            score += 0.05
            reasons.append("flag-of-convenience")

        return min(score, 1.0), reasons

    def detect(self, update: dict[str, Any]) -> DetectionResult:
        mmsi = update.get("mmsi")
        if mmsi is None:
            return DetectionResult(False, 0.0, [], self._model_name)

        vessel_mmsi = int(mmsi)
        features = self._features_from_history(vessel_mmsi, update)
        dark_score, dark_reasons = self._inactive_reappearance_score(vessel_mmsi, update)

        if self._model is not None:
            vector = [[features["mean_speed"], features["turn_rate"], features["radius_km"], features["coverage_count"]]]
            try:
                if hasattr(self._model, "predict_proba"):
                    ais_score = float(self._model.predict_proba(vector)[0][1])
                else:
                    ais_score = 1.0 if int(self._model.predict(vector)[0]) == 1 else 0.0

                ais_score = min(1.0, ais_score + dark_score)
                ais_reasons = []
                if ais_score >= self._flag_threshold:
                    ais_reasons.append("ml-model-flag")
                ais_reasons.extend(dark_reasons)

                gfw_data = self._extract_gfw_data(update)
                if gfw_data is not None:
                    gfw_score, gfw_reasons = self.calculate_gfw_risk_score(gfw_data)
                    score = (ais_score * 0.40) + (gfw_score * 0.60)
                    reasons = ais_reasons + gfw_reasons
                else:
                    score = ais_score
                    reasons = ais_reasons

                flagged = score >= self._flag_threshold
                return DetectionResult(flagged, min(score, 1.0), reasons, self._model_name)
            except Exception:
                pass

        ais_score, ais_reasons = self._heuristic_score(features)
        ais_score = min(1.0, ais_score + dark_score)
        ais_reasons.extend(dark_reasons)

        gfw_data = self._extract_gfw_data(update)
        if gfw_data is not None:
            gfw_score, gfw_reasons = self.calculate_gfw_risk_score(gfw_data)
            score = (ais_score * 0.40) + (gfw_score * 0.60)
            reasons = ais_reasons + gfw_reasons
        else:
            score = ais_score
            reasons = ais_reasons

        flagged = score >= self._flag_threshold
        return DetectionResult(flagged, min(score, 1.0), reasons, self._model_name)

    def evaluate(self, update: dict[str, Any]) -> DetectionResult:
        return self.detect(update)
