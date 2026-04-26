# AIS Real-Time Tracker

## Run

```bash
cd c:\projects\rationsence\ais_realtime_tracker
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Set environment variables:

```bash
set AIS_API_KEY=YOUR_AISSTREAM_API_KEY
set AIS_BOUNDING_BOXES=[[[6.0,68.0],[24.0,97.0]]]
set AIS_FILTER_MMSI=
set HOST=0.0.0.0
set PORT=8000
```

Start server:

```bash
python main.py
```

## Endpoints

- `GET /health`
- `GET /ships`
- `GET /ship/{mmsi}`
- `GET /` (Leaflet frontend)

## Notes

- API key is only used in backend (never exposed in browser).
- Default bounding box is India coastal region if `AIS_BOUNDING_BOXES` is not set.
