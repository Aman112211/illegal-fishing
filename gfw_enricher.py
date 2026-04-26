from __future__ import annotations

import logging
import math
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import requests

from store import VesselStore

LOGGER = logging.getLogger("ais.gfw")
GFW_BASE_URL = "https://gateway.api.globalfishingwatch.org/v3"


class GFWEnricher:
    def __init__(
        self,
        store: VesselStore,
        run_coro: Callable[[Any], Any],
        api_token: str | None,
        enrichment_interval: int = 300,
        rate_limit_delay: float = 1.0,
        lookback_days_insights: int = 90,
        lookback_days_events: int = 30,
    ) -> None:
        self.store = store
        self.run_coro = run_coro
        self.api_token = (api_token or "").strip()
        self.enrichment_interval = max(int(enrichment_interval), 30)
        self.rate_limit_delay = max(float(rate_limit_delay), 0.0)
        self.lookback_days_insights = max(int(lookback_days_insights), 1)
        self.lookback_days_events = max(int(lookback_days_events), 1)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._api_connected = False
        self._last_success_epoch: float | None = None

    @property
    def api_connected(self) -> bool:
        return bool(self.api_token and self._api_connected)

    @staticmethod
    def _now_utc() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _iso(dt: datetime) -> str:
        return dt.replace(microsecond=0).isoformat()

    @staticmethod
    def _to_epoch(value: Any) -> float | None:
        if not value:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
            except ValueError:
                return None
        return None

    @staticmethod
    def _safe_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        try:
            num = float(value)
            return num if math.isfinite(num) else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _extract_items(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [x for x in payload if isinstance(x, dict)]
        if not isinstance(payload, dict):
            return []

        for key in ("entries", "data", "results", "items", "vessels"):
            value = payload.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
            if isinstance(value, dict):
                nested = GFWEnricher._extract_items(value)
                if nested:
                    return nested

        return []

    @staticmethod
    def _dig(payload: Any, path: list[str], default: Any = None) -> Any:
        current = payload
        for key in path:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    def _headers(self, with_json: bool = False) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_token}"}
        if with_json:
            headers["Content-Type"] = "application/json"
        return headers

    def _request_get(
        self,
        endpoint: str,
        params: dict[str, Any],
        mmsi: int | None = None,
        timeout: float = 20.0,
    ) -> dict[str, Any] | list[Any] | None:
        if not self.api_token:
            return None
        try:
            response = requests.get(
                f"{GFW_BASE_URL}{endpoint}",
                headers=self._headers(),
                params=params,
                timeout=timeout,
            )
            response.raise_for_status()
            self._api_connected = True
            self._last_success_epoch = time.time()
            return response.json()
        except Exception as exc:
            target = str(mmsi) if mmsi is not None else "unknown"
            LOGGER.warning("[GFW ERROR] %s failed for %s: %s", endpoint, target, exc)
            return None
        finally:
            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)

    def _request_post(
        self,
        endpoint: str,
        params: dict[str, Any] | None,
        body: dict[str, Any],
        mmsi: int | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any] | list[Any] | None:
        if not self.api_token:
            return None
        try:
            response = requests.post(
                f"{GFW_BASE_URL}{endpoint}",
                headers=self._headers(with_json=True),
                params=params,
                json=body,
                timeout=timeout,
            )
            response.raise_for_status()
            self._api_connected = True
            self._last_success_epoch = time.time()
            return response.json()
        except Exception as exc:
            target = str(mmsi) if mmsi is not None else "unknown"
            LOGGER.warning("[GFW ERROR] %s failed for %s: %s", endpoint, target, exc)
            return None
        finally:
            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def enrich_vessel(self, mmsi: int, vessel_name: str | None = None) -> dict[str, Any]:
        params = {
            "query": str(mmsi),
            "datasets[0]": "public-global-vessel-identity:latest",
        }
        payload = self._request_get("/vessels/search", params=params, mmsi=mmsi)
        if not payload:
            return {}

        vessels = self._extract_items(payload)
        vessel = vessels[0] if vessels else payload if isinstance(payload, dict) else {}
        if not isinstance(vessel, dict):
            return {}

        self_reported = vessel.get("selfReportedInfo") or []
        self_reported_first = self_reported[0] if isinstance(self_reported, list) and self_reported else {}
        vessel_id = self_reported_first.get("id") or vessel.get("id")

        registry_info = vessel.get("registryInfo")
        combined_sources = vessel.get("combinedSourcesInfo")

        authorizations = None
        if isinstance(registry_info, dict):
            authorizations = registry_info.get("authorizations")
        elif isinstance(registry_info, list) and registry_info:
            first = registry_info[0]
            if isinstance(first, dict):
                authorizations = first.get("authorizations")

        has_authorization = None
        if isinstance(authorizations, list):
            has_authorization = len(authorizations) > 0
        elif isinstance(authorizations, dict):
            has_authorization = bool(authorizations)

        geartype = vessel.get("geartype") or vessel.get("gearType")
        if not geartype and isinstance(combined_sources, dict):
            geartype = combined_sources.get("gearType") or combined_sources.get("geartype")

        gfw_identity = {
            "vessel_name": vessel.get("name") or vessel_name,
            "callsign": vessel.get("callsign"),
            "shiptype": vessel.get("shiptype") or vessel.get("shipType"),
            "lengthM": vessel.get("lengthM"),
            "registryInfo": registry_info,
            "combinedSourcesInfo": combined_sources,
        }

        LOGGER.info("[GFW] Enriching MMSI %s -> vessel_id %s", mmsi, vessel_id)

        return {
            "gfw_vessel_id": vessel_id,
            "gfw_flag": vessel.get("flag"),
            "gfw_geartype": geartype,
            "gfw_imo": vessel.get("imo"),
            "gfw_authorized": has_authorization,
            "gfw_identity": gfw_identity,
            "_gfw_identity_last_refreshed": self._iso(self._now_utc()),
        }

    def check_vessel_insights(self, vessel_id: str) -> dict[str, Any]:
        end_date = self._now_utc().date()
        start_date = (self._now_utc() - timedelta(days=self.lookback_days_insights)).date()

        body = {
            "includes": ["FISHING", "GAP", "COVERAGE", "VESSEL-IDENTITY-IUU-VESSEL-LIST"],
            "startDate": start_date.isoformat(),
            "endDate": end_date.isoformat(),
            "vessels": [{"datasetId": "public-global-vessel-identity:latest", "vesselId": vessel_id}],
        }
        payload = self._request_post("/insights/vessels", params=None, body=body)
        if not payload:
            return {}

        rows = self._extract_items(payload)
        row = rows[0] if rows else payload if isinstance(payload, dict) else {}
        if not isinstance(row, dict):
            return {}

        gap_count = self._safe_int(self._dig(row, ["gap", "periodSelectedCounters", "events"], 0), 0)
        mpa_count = self._safe_int(
            self._dig(row, ["apparentFishing", "periodSelectedCounters", "eventsInNoTakeMPAs"], 0),
            0,
        )
        unauthorized_count = self._safe_int(
            self._dig(row, ["apparentFishing", "periodSelectedCounters", "eventsInRFMOWithoutKnownAuthorization"], 0),
            0,
        )

        iuu_section = row.get("vesselIdentityIuuVesselList") or row.get("vessel-identity-iuu-vessel-list") or {}
        iuu_list_count = self._safe_int(self._dig(iuu_section, ["periodSelectedCounters", "events"], 0), 0)
        if iuu_list_count == 0:
            iuu_list_count = self._safe_int(self._dig(iuu_section, ["periodSelectedCounters", "listings"], 0), 0)
        iuu_listed = iuu_list_count > 0

        coverage = self._safe_float(self._dig(row, ["coverage", "periodSelectedCounters", "coverage"], None))
        if coverage is None:
            coverage = self._safe_float(self._dig(row, ["coverage", "periodSelectedCounters", "percentage"], None))

        LOGGER.info("[GFW] Insights for %s: IUU=%s, gaps=%s", vessel_id, iuu_listed, gap_count)

        return {
            "iuu_listed": iuu_listed,
            "iuu_list_count": iuu_list_count,
            "ais_gap_count": gap_count,
            "fishing_in_mpa_count": mpa_count,
            "fishing_unauthorized_count": unauthorized_count,
            "ais_coverage": coverage,
        }

    def check_vessel_events(self, vessel_id: str) -> dict[str, Any]:
        end_date = self._now_utc().date()
        start_date = (self._now_utc() - timedelta(days=self.lookback_days_events)).date()

        base_params = {
            "vessels[0]": vessel_id,
            "start-date": start_date.isoformat(),
            "end-date": end_date.isoformat(),
            "limit": 10,
            "offset": 0,
        }

        encounter_payload = self._request_get(
            "/events",
            params={**base_params, "datasets[0]": "public-global-encounters-events:latest"},
        )
        loiter_payload = self._request_get(
            "/events",
            params={**base_params, "datasets[0]": "public-global-loitering-events:latest"},
        )

        encounters = self._extract_items(encounter_payload) if encounter_payload else []
        loitering = self._extract_items(loiter_payload) if loiter_payload else []

        encounter_details: list[dict[str, Any]] = []
        for event in encounters[:10]:
            encounter_details.append(
                {
                    "id": event.get("id"),
                    "start": event.get("start") or event.get("startDate"),
                    "end": event.get("end") or event.get("endDate"),
                    "type": event.get("type") or "encounter",
                }
            )

        return {
            "encounter_count": len(encounters),
            "loitering_count": len(loitering),
            "encounter_details": encounter_details,
        }

    def get_sar_dark_vessel_detections(self, lat: float, lon: float, radius_km: float = 5) -> dict[str, Any]:
        radius_km = max(float(radius_km), 1.0)
        end_date = self._now_utc().date()
        start_date = (self._now_utc() - timedelta(days=7)).date()

        lat_delta = radius_km / 111.0
        lon_scale = max(math.cos(math.radians(lat)), 0.2)
        lon_delta = radius_km / (111.0 * lon_scale)

        min_lat, max_lat = lat - lat_delta, lat + lat_delta
        min_lon, max_lon = lon - lon_delta, lon + lon_delta

        polygon = [
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat],
        ]

        params = {
            "datasets[0]": "public-global-sar-presence:latest",
            "format": "JSON",
            "temporal-resolution": "ENTIRE",
            "spatial-resolution": "HIGH",
            "date-range": f"{start_date.isoformat()},{end_date.isoformat()}",
            "filters[0]": "matched='false'",
        }

        body = {"geojson": {"type": "Polygon", "coordinates": [polygon]}}
        payload = self._request_post("/4wings/report", params=params, body=body)
        if not payload:
            return {"dark_vessel_nearby": False, "detection_count": 0}

        detections = self._extract_items(payload)
        detection_count = len(detections)
        if detection_count == 0 and isinstance(payload, dict):
            if isinstance(payload.get("features"), list):
                detection_count = len(payload.get("features", []))

        return {
            "dark_vessel_nearby": detection_count > 0,
            "detection_count": detection_count,
        }

    def _is_stale(self, vessel: dict[str, Any], key: str, ttl_seconds: int) -> bool:
        ts = self._to_epoch(vessel.get(key))
        if ts is None:
            return True
        return (time.time() - ts) > ttl_seconds

    def _enrich_single(self, mmsi: int, vessel: dict[str, Any], force: bool = False) -> dict[str, Any] | None:
        updates: dict[str, Any] = {}

        stale_for_base_refresh = self._is_stale(vessel, "gfw_last_enriched", 1800)
        should_refresh_identity = force or self._is_stale(vessel, "_gfw_identity_last_refreshed", 1800)
        if should_refresh_identity or not vessel.get("gfw_vessel_id"):
            try:
                identity = self.enrich_vessel(mmsi=mmsi, vessel_name=vessel.get("vessel_name"))
                updates.update(identity)
            except Exception as exc:
                LOGGER.warning("[GFW ERROR] /vessels/search failed for %s: %s", mmsi, exc)

        vessel_id = updates.get("gfw_vessel_id") or vessel.get("gfw_vessel_id")
        if not vessel_id:
            if updates:
                updates["gfw_last_enriched"] = self._iso(self._now_utc())
                return self.run_coro(self.store.update_gfw_fields(mmsi, updates))
            return None

        is_flagged = bool(vessel.get("flagged_illegal_fishing"))

        insights_ttl = 3600 if is_flagged else 21600
        should_refresh_insights = force or stale_for_base_refresh or self._is_stale(vessel, "_gfw_insights_last_refreshed", insights_ttl)
        if should_refresh_insights:
            try:
                insights = self.check_vessel_insights(str(vessel_id))
                updates.update(
                    {
                        "gfw_iuu_listed": bool(insights.get("iuu_listed")),
                        "gfw_iuu_list_count": int(insights.get("iuu_list_count") or 0),
                        "gfw_ais_gap_count": int(insights.get("ais_gap_count") or 0),
                        "gfw_fishing_mpa_count": int(insights.get("fishing_in_mpa_count") or 0),
                        "gfw_unauthorized_count": int(insights.get("fishing_unauthorized_count") or 0),
                        "gfw_ais_coverage": insights.get("ais_coverage"),
                        "_gfw_insights_last_refreshed": self._iso(self._now_utc()),
                    }
                )
            except Exception as exc:
                LOGGER.warning("[GFW ERROR] /insights/vessels failed for %s: %s", mmsi, exc)

        if is_flagged and (force or self._is_stale(vessel, "_gfw_events_last_refreshed", 3600)):
            try:
                events = self.check_vessel_events(str(vessel_id))
                updates.update(
                    {
                        "gfw_encounter_count": int(events.get("encounter_count") or 0),
                        "gfw_loitering_count": int(events.get("loitering_count") or 0),
                        "gfw_encounter_details": events.get("encounter_details") or [],
                        "_gfw_events_last_refreshed": self._iso(self._now_utc()),
                    }
                )
            except Exception as exc:
                LOGGER.warning("[GFW ERROR] /events failed for %s: %s", mmsi, exc)

        lat = self._safe_float(vessel.get("lat"))
        lon = self._safe_float(vessel.get("lon"))
        if is_flagged and lat is not None and lon is not None:
            if force or self._is_stale(vessel, "_gfw_dark_last_refreshed", 900):
                try:
                    sar = self.get_sar_dark_vessel_detections(lat, lon, radius_km=5)
                    updates.update(
                        {
                            "gfw_dark_vessel_nearby": bool(sar.get("dark_vessel_nearby")),
                            "gfw_dark_detection_count": int(sar.get("detection_count") or 0),
                            "_gfw_dark_last_refreshed": self._iso(self._now_utc()),
                        }
                    )
                except Exception as exc:
                    LOGGER.warning("[GFW ERROR] /4wings/report failed for %s: %s", mmsi, exc)

        if updates:
            updates["gfw_last_enriched"] = self._iso(self._now_utc())
            return self.run_coro(self.store.update_gfw_fields(mmsi, updates))
        return None

    def _priority(self, vessel: dict[str, Any]) -> tuple[int, float]:
        last_enriched_epoch = self._to_epoch(vessel.get("gfw_last_enriched"))
        now = time.time()
        age = (now - last_enriched_epoch) if last_enriched_epoch is not None else float("inf")

        if vessel.get("gfw_last_enriched") is None:
            return (0, -age)
        if vessel.get("flagged_illegal_fishing"):
            return (1, -age)
        if float(vessel.get("illegal_fishing_score") or 0.0) > 0.35 and not vessel.get("gfw_vessel_id"):
            return (2, -age)
        return (3, -age)

    def enrich_now(self, mmsi: int, force: bool = False) -> dict[str, Any] | None:
        try:
            vessel = self.run_coro(self.store.get_one(mmsi))
        except Exception:
            return None
        if not vessel:
            return None
        return self._enrich_single(mmsi, vessel, force=force)

    def _run_loop(self) -> None:
        if not self.api_token:
            LOGGER.warning("GFW_API_TOKEN not configured; GFW enrichment is disabled")
            return

        while not self._stop_event.is_set():
            try:
                snapshot = self.run_coro(self.store.get_snapshot_items())
                ordered = sorted(snapshot, key=lambda item: self._priority(item[1]))

                for mmsi, vessel in ordered:
                    if self._stop_event.is_set():
                        break

                    try:
                        stale_for_base_refresh = self._is_stale(vessel, "gfw_last_enriched", 1800)
                        high_ais_no_gfw = float(vessel.get("illegal_fishing_score") or 0.0) > 0.35 and not vessel.get("gfw_vessel_id")
                        if vessel.get("gfw_last_enriched") is None or stale_for_base_refresh or vessel.get("flagged_illegal_fishing") or high_ais_no_gfw:
                            self._enrich_single(mmsi, vessel, force=False)
                    except Exception as exc:
                        LOGGER.warning("[GFW ERROR] loop failed for %s: %s", mmsi, exc)
            except Exception as exc:
                LOGGER.warning("[GFW ERROR] cycle failed for unknown: %s", exc)

            self._stop_event.wait(self.enrichment_interval)


def from_env(store: VesselStore, run_coro: Callable[[Any], Any]) -> GFWEnricher:
    return GFWEnricher(
        store=store,
        run_coro=run_coro,
        api_token=os.getenv("GFW_API_TOKEN"),
        enrichment_interval=int(os.getenv("GFW_ENRICHMENT_INTERVAL", "300")),
        rate_limit_delay=float(os.getenv("GFW_RATE_LIMIT_DELAY", "1.0")),
        lookback_days_insights=int(os.getenv("GFW_LOOKBACK_DAYS_INSIGHTS", "90")),
        lookback_days_events=int(os.getenv("GFW_LOOKBACK_DAYS_EVENTS", "30")),
    )
