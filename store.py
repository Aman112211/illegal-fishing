from __future__ import annotations

import asyncio
import time
from typing import Any


class VesselStore:
    def __init__(self) -> None:
        self._vessels: dict[int, dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _gfw_defaults() -> dict[str, Any]:
        return {
            "gfw_vessel_id": None,
            "gfw_flag": None,
            "gfw_geartype": None,
            "gfw_imo": None,
            "gfw_authorized": None,
            "gfw_iuu_listed": False,
            "gfw_ais_gap_count": 0,
            "gfw_fishing_mpa_count": 0,
            "gfw_unauthorized_count": 0,
            "gfw_encounter_count": 0,
            "gfw_loitering_count": 0,
            "gfw_dark_vessel_nearby": False,
            "gfw_ais_coverage": None,
            "gfw_risk_score": None,
            "gfw_last_enriched": None,
        }

    async def upsert(self, mmsi: int, data: dict[str, Any]) -> None:
        async with self._lock:
            existing = self._vessels.get(mmsi, {})
            merged = {**self._gfw_defaults(), **existing, **data}
            self._vessels[mmsi] = merged

    async def update_gfw_fields(self, mmsi: int, gfw_data: dict[str, Any]) -> dict[str, Any] | None:
        async with self._lock:
            existing = self._vessels.get(mmsi)
            if not existing:
                return None
            updated = {**self._gfw_defaults(), **existing, **gfw_data}
            self._vessels[mmsi] = updated
            return updated.copy()

    async def get_snapshot_items(self) -> list[tuple[int, dict[str, Any]]]:
        async with self._lock:
            return [(mmsi, record.copy()) for mmsi, record in self._vessels.items()]

    async def count_gfw_enriched(self) -> int:
        async with self._lock:
            return sum(1 for vessel in self._vessels.values() if vessel.get("gfw_last_enriched"))

    async def get_all(self) -> dict[int, dict[str, Any]]:
        async with self._lock:
            return {mmsi: record.copy() for mmsi, record in self._vessels.items()}

    async def get_one(self, mmsi: int) -> dict[str, Any] | None:
        async with self._lock:
            item = self._vessels.get(mmsi)
            return item.copy() if item else None

    async def prune_stale(self, ttl_seconds: int = 1800) -> int:
        now = time.time()
        async with self._lock:
            stale = [
                mmsi
                for mmsi, vessel in self._vessels.items()
                if (now - float(vessel.get("last_updated_epoch", now))) > ttl_seconds
            ]
            for mmsi in stale:
                del self._vessels[mmsi]
            return len(stale)
