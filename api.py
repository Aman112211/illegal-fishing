from __future__ import annotations

import asyncio
import atexit
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Thread
from typing import Any

from flask import Flask, jsonify, send_from_directory

from gfw_enricher import GFWEnricher
from ml_detector import IllegalFishingDetector
from store import VesselStore
from websocket_client import AISWebSocketClient


class AISRuntime:
    def __init__(self, client: AISWebSocketClient) -> None:
        self._client = client
        self._loop = asyncio.new_event_loop()
        self._thread = Thread(target=self._run_loop, daemon=True)
        self._started = False

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def start(self) -> None:
        if self._started:
            return

        self._thread.start()
        self._loop.call_soon_threadsafe(lambda: asyncio.create_task(self._client.run_forever()))
        self._started = True

    def run_coro(self, coro: Any) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=10)

    def stop(self) -> None:
        if not self._started:
            return

        try:
            self.run_coro(self._client.stop())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2)
            self._started = False


def create_app(
    api_key: str,
    bounding_boxes: list[list[list[float]]],
    detector_model_path: str | None = None,
    detector_threshold: float = 0.70,
    suspicious_zones: list[list[list[float]]] | None = None,
    inactive_gap_seconds: float = 1800.0,
    near_zone_km: float = 40.0,
    heading_toward_zone_max_delta: float = 35.0,
    filter_ship_mmsi: list[int] | None = None,
) -> Flask:
    store = VesselStore()
    detector = IllegalFishingDetector(
        model_path=detector_model_path,
        flag_threshold=detector_threshold,
        suspicious_zones=suspicious_zones,
        inactive_gap_seconds=inactive_gap_seconds,
        near_zone_km=near_zone_km,
        heading_toward_zone_max_delta=heading_toward_zone_max_delta,
    )
    client = AISWebSocketClient(
        api_key=api_key,
        bounding_boxes=bounding_boxes,
        store=store,
        detector=detector,
        filter_ship_mmsi=filter_ship_mmsi,
        filter_message_types=None,
    )
    runtime = AISRuntime(client)
    runtime.start()
    atexit.register(runtime.stop)

    gfw_enricher = GFWEnricher(
        store=store,
        run_coro=runtime.run_coro,
        api_token=os.getenv("GFW_API_TOKEN"),
        enrichment_interval=int(os.getenv("GFW_ENRICHMENT_INTERVAL", "300")),
        rate_limit_delay=float(os.getenv("GFW_RATE_LIMIT_DELAY", "1.0")),
        lookback_days_insights=int(os.getenv("GFW_LOOKBACK_DAYS_INSIGHTS", "90")),
        lookback_days_events=int(os.getenv("GFW_LOOKBACK_DAYS_EVENTS", "30")),
    )
    gfw_enricher.start()
    atexit.register(gfw_enricher.stop)

    static_dir = Path(__file__).parent / "frontend"
    app = Flask(__name__, static_folder=str(static_dir), static_url_path="/static")

    app.config["STORE"] = store
    app.config["CLIENT"] = client
    app.config["RUNTIME"] = runtime
    app.config["DETECTOR"] = detector
    app.config["GFW_ENRICHER"] = gfw_enricher

    def _is_stale_gfw(last_enriched: str | None, max_age: timedelta) -> bool:
        if not last_enriched:
            return True
        try:
            dt = datetime.fromisoformat(last_enriched.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - dt) > max_age
        except ValueError:
            return True

    def _gfw_fields(item: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in item.items() if k.startswith("gfw_")}

    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    @app.get("/health")
    def health() -> Any:
        gfw_enriched_vessels = runtime.run_coro(store.count_gfw_enriched())
        return jsonify({
            "status": "ok",
            "connected": client.is_connected,
            "received_messages": client.received_count,
            "processed_messages": client.message_count,
            "last_message_type": client.last_message_type,
            "detector_model": detector.model_name,
            "detector_threshold": detector_threshold,
            "gfw_api_connected": gfw_enricher.api_connected,
            "gfw_enriched_vessels": gfw_enriched_vessels,
        })

    @app.get("/ships")
    def ships() -> Any:
        records = runtime.run_coro(store.get_all())
        items = list(records.values())
        items.sort(key=lambda item: item.get("last_updated_epoch", 0), reverse=True)
        return jsonify(items)

    @app.get("/ship/<int:mmsi>")
    def ship(mmsi: int) -> Any:
        item = runtime.run_coro(store.get_one(mmsi))
        if not item:
            return jsonify({"detail": "Ship not found"}), 404
        return jsonify(item)

    @app.get("/ship/<int:mmsi>/gfw")
    def ship_gfw(mmsi: int) -> Any:
        item = runtime.run_coro(store.get_one(mmsi))
        if not item:
            return jsonify({"detail": "Ship not found"}), 404

        if _is_stale_gfw(item.get("gfw_last_enriched"), timedelta(hours=6)):
            refreshed = gfw_enricher.enrich_now(mmsi, force=True)
            if refreshed:
                item = refreshed

        payload = {
            "mmsi": item.get("mmsi"),
            "vessel_name": item.get("vessel_name"),
            **_gfw_fields(item),
        }
        return jsonify(payload)

    @app.get("/flagged")
    def flagged() -> Any:
        records = runtime.run_coro(store.get_all())
        items = [v for v in records.values() if bool(v.get("flagged_illegal_fishing"))]
        items.sort(key=lambda item: float(item.get("illegal_fishing_score") or 0.0), reverse=True)
        return jsonify(items)

    if static_dir.exists():
        @app.get("/")
        def root() -> Any:
            return send_from_directory(static_dir, "index.html")

    return app
