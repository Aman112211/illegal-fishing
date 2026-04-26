from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from ml_detector import IllegalFishingDetector
from processor import extract_error_message, extract_position_update
from store import VesselStore

LOGGER = logging.getLogger("ais.websocket")
AIS_STREAM_URL = "wss://stream.aisstream.io/v0/stream"


class FatalSubscriptionError(Exception):
    pass


class AISWebSocketClient:
    def __init__(
        self,
        api_key: str,
        bounding_boxes: list[list[list[float]]],
        store: VesselStore,
        detector: IllegalFishingDetector,
        filter_ship_mmsi: list[int] | None = None,
        filter_message_types: list[str] | None = None,
        endpoint: str = AIS_STREAM_URL,
    ) -> None:
        self.api_key = api_key
        self.bounding_boxes = bounding_boxes
        self.filter_ship_mmsi = filter_ship_mmsi or []
        self.filter_message_types = filter_message_types or []
        self.endpoint = endpoint
        self.store = store
        self.detector = detector

        self._stop_event = asyncio.Event()
        self._connected = False
        self._message_count = 0
        self._received_count = 0
        self._last_message_type = "unknown"

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def message_count(self) -> int:
        return self._message_count

    @property
    def received_count(self) -> int:
        return self._received_count

    @property
    def last_message_type(self) -> str:
        return self._last_message_type

    def _build_subscription(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "APIKey": self.api_key,
            "BoundingBoxes": self.bounding_boxes,
        }
        if self.filter_message_types:
            payload["FilterMessageTypes"] = self.filter_message_types
        if self.filter_ship_mmsi:
            payload["FiltersShipMMSI"] = self.filter_ship_mmsi
        return payload

    async def stop(self) -> None:
        self._stop_event.set()

    async def run_forever(self) -> None:
        backoff_seconds = 1

        while not self._stop_event.is_set():
            try:
                await self._run_once()
                backoff_seconds = 1
            except FatalSubscriptionError as exc:
                LOGGER.error("Fatal subscription error: %s", exc)
                await asyncio.sleep(10)
            except (ConnectionClosed, WebSocketException, OSError) as exc:
                LOGGER.warning("WebSocket disconnected: %s", exc)
                await asyncio.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 30)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # defensive guard for long-running service
                LOGGER.exception("Unexpected AIS client error: %s", exc)
                await asyncio.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 30)

    async def _run_once(self) -> None:
        try:
            async with websockets.connect(
                self.endpoint,
                ping_interval=20,
                ping_timeout=20,
                max_queue=4096,
                close_timeout=3,
            ) as websocket:
                self._connected = True

                # Subscription is sent immediately to satisfy the 3-second requirement.
                await websocket.send(json.dumps(self._build_subscription()))
                LOGGER.info("AIS subscription sent")

                prune_counter = 0

                while not self._stop_event.is_set():
                    raw = await websocket.recv()
                    if not raw:
                        continue

                    self._received_count += 1
                    message = json.loads(raw)
                    self._last_message_type = str(message.get("MessageType") or "unknown")

                    err = extract_error_message(message)
                    if err:
                        lowered = err.lower()
                        if "invalid" in lowered and "key" in lowered:
                            raise FatalSubscriptionError(err)
                        if "throttle" in lowered or "rate" in lowered:
                            LOGGER.warning("AIS throttling notice: %s", err)
                            await asyncio.sleep(0.5)
                            continue
                        LOGGER.warning("AIS server message: %s", err)
                        continue

                    parsed = extract_position_update(message)
                    if not parsed:
                        continue

                    mmsi, payload = parsed
                    existing = await self.store.get_one(mmsi)
                    if existing:
                        for key, value in existing.items():
                            if key.startswith("gfw_"):
                                payload[key] = value

                    detection = self.detector.detect(payload)
                    payload["flagged_illegal_fishing"] = detection.flagged
                    payload["illegal_fishing_score"] = round(detection.score, 4)
                    payload["illegal_fishing_reasons"] = detection.reasons
                    payload["detector_model"] = detection.model_name

                    if any(key.startswith("gfw_") for key in payload):
                        gfw_score, _ = self.detector.calculate_gfw_risk_score(payload)
                        payload["gfw_risk_score"] = round(gfw_score, 4)

                    await self.store.upsert(mmsi, payload)
                    self._message_count += 1

                    prune_counter += 1
                    if prune_counter >= 1000:
                        await self.store.prune_stale(ttl_seconds=1800)
                        prune_counter = 0
        finally:
            self._connected = False
