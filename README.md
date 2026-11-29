# Elansol Real-Time Vehicle Analytics

An end-to-end reference implementation for the Computer Vision Intern assignment: RTSP ingestion with MediaMTX, NVIDIA DeepStream detection/tracking, line-crossing event persistence in PostgreSQL, and a React analytics dashboard.

> **Execution modes:** The API + dashboard + MediaMTX can be run locally with Docker. `scripts/demo_events.py` generates explicitly synthetic records so the UI can be demonstrated on a normal Windows/Linux laptop. It is **not** a computer-vision detector. Actual inference requires an NVIDIA GPU, compatible NVIDIA driver + DeepStream SDK, a detector model/config compatible with your installed DeepStream release, and (for neural colour classification) a trained colour-classifier model. Do not describe synthetic mode as a live AI detection in your submission.

## Architecture

```text
MP4 / IP Camera
      | FFmpeg publisher (RTSP)
      v
MediaMTX :8554/traffic  ----------------------> HLS :8888 / WebRTC :8889
      |
      v
DeepStream: nvstreammux -> PGIE vehicle detector -> nvtracker -> SGIE colour classifier
      |                                                        |
      | tracked object IDs + boundary crossing                 | crop classifier metadata
      +--------------------------+-----------------------------+
                                 v
                     async event queue / REST
                                 v
                     FastAPI -> PostgreSQL
                                 v
                      React dashboard (2s poll)
```

## 1. Prerequisites

### Laptop demo (Windows 11 / Linux / macOS)
- Docker Desktop with Docker Compose v2
- Python 3.10+
- Node.js 20+ and npm
- FFmpeg (only needed to publish an MP4 to MediaMTX)

### Real DeepStream inference
- NVIDIA GPU supported by the selected DeepStream release, matching NVIDIA driver and CUDA/TensorRT stack
- NVIDIA DeepStream SDK and Python bindings (`pyds`) installed in the same environment
- A primary vehicle detector model and its matching DeepStream `nvinfer` config/parser
- Optional secondary vehicle-colour classifier model + labels

DeepStream is not installed by this Docker Compose file. Use NVIDIA's official DeepStream installation guide for the exact OS/GPU/SDK combination. The DeepStream sample application must be run on the NVIDIA host or a correctly configured NVIDIA container.

## 2. Start database, API and MediaMTX

From the repository root:

```bash
docker compose up -d --build
docker compose ps
```

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health
- MediaMTX RTSP publish/read endpoint: `rtsp://localhost:8554/traffic`
- HLS endpoint: `http://localhost:8888/traffic/index.m3u8`

PostgreSQL database: `vehicle_analytics`; user: `vehicle_user`. Change the development password in `docker-compose.yml` before exposing this service beyond localhost.

## 3. Start the React dashboard

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dashboard polls `/api/analytics` and `/api/events` every two seconds. It shows total crossing events, colour/category charts, and the latest event table.

## 4. Demonstrate the API/dashboard without a GPU

Keep Docker services running. In another terminal from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python scripts/demo_events.py
```

The dashboard will populate. Stop with Ctrl+C. These are synthetic demo events, not detector output. Clear the database with:

```bash
curl -X DELETE http://localhost:8000/api/events
```

PowerShell equivalent:

```powershell
Invoke-RestMethod -Method Delete http://localhost:8000/api/events
```

## 5. Publish an MP4 to MediaMTX

With MediaMTX running, use an MP4 traffic clip you are permitted to use:

```bash
ffmpeg -re -stream_loop -1 -i ./assets/traffic.mp4 -an -c:v libx264 -preset veryfast -tune zerolatency -f rtsp rtsp://localhost:8554/traffic
```

Verify with VLC (`Media > Open Network Stream`) using `rtsp://localhost:8554/traffic`. If using a physical IP camera, set `RTSP_URI` in the DeepStream environment to its RTSP URL (credentials should be supplied securely, not committed to Git).

## 6. Configure and run DeepStream

The integration entry point is `deepstream/deepstream_app.py`. It builds this GStreamer chain:

`uridecodebin -> nvstreammux -> nvinfer (PGIE) -> nvtracker -> [nvinfer (SGIE)] -> nvvideoconvert -> nvdsosd -> nveglglessink`

1. Install DeepStream and `pyds` according to NVIDIA's guide for your platform.
2. Put the detector model, labels and any parser library in `deepstream/models/` (models are intentionally not bundled; verify redistribution/licensing and model compatibility).
3. Edit `deepstream/config/pgie_config.txt` so the ONNX/engine/labels/parser and class IDs match the exact detector you installed. `VEHICLE_CLASSES` in `deepstream_app.py` currently uses COCO IDs: car=2, motorcycle=3, bus=5, truck=7. If your detector has different IDs, update the mapping.
4. Configure tracker paths in `deepstream/config/tracker_config.yml` for your installed SDK. The provided path targets the standard DeepStream installation layout.
5. For neural colour classification, provide `vehicle_color_classifier.onnx`, labels and generated engine, then set `USE_SGIE=1`. The SGIE config is set to `process-mode=2` (secondary classifier) and `operate-on-gie-id=1`. The probe reads classifier label metadata. With `USE_SGIE=0`, the pipeline uses an HSV crop heuristic as a fallback attribute estimate; this is not a trained classifier.
6. Ensure API is reachable from the DeepStream host/container. Set `API_URL`, `RTSP_URI`, `PGIE_CONFIG`, `TRACKER_CONFIG`, `LINE_Y` (0–1), `CAMERA_ID`.

Example (run from `deepstream/` inside the DeepStream environment):

```bash
export RTSP_URI=rtsp://127.0.0.1:8554/traffic
export API_URL=http://127.0.0.1:8000/api/events
export USE_SGIE=1
python3 deepstream_app.py
```

Windows PowerShell is not a supported native DeepStream runtime. Run DeepStream on a supported NVIDIA Linux host/container and point it to the MediaMTX/API network endpoints.

### Counting logic

The probe runs after `nvtracker`. For each vehicle object it reads the tracker ID and bounding-box centre Y coordinate. A crossing is registered when the centre moves from one side of `LINE_Y * frame_height` to the other. The tracker ID is stored in `counted_ids`, preventing repeated counts for the same track. Event persistence is placed on a bounded queue and a background worker posts to FastAPI, keeping network I/O off the GStreamer streaming callback.

**Operational note:** the current sample retains counted IDs for the process lifetime. For long-running deployments, add track-expiry cleanup and per-camera ID scoping/restart handling. Validate the direction convention and class mapping against your actual model/video before reporting metrics.

## 7. API

- `GET /health`
- `POST /api/events` — persist a crossing event
- `GET /api/events?limit=50` — recent events
- `GET /api/analytics` — total, counts by colour/type, latest timestamp
- `DELETE /api/events` — development-only history reset

Example event:

```json
{
  "vehicle_id": "track-104",
  "vehicle_type": "car",
  "color": "white",
  "direction": "down",
  "confidence": 0.94,
  "camera_id": "camera-01"
}
```

## 8. Repository layout

```text
backend/                 FastAPI + SQLAlchemy + PostgreSQL
frontend/                React + Vite + Recharts dashboard
deepstream/deepstream_app.py  DeepStream GStreamer pipeline and metadata probe
deepstream/config/       PGIE, SGIE and tracker configuration templates
mediamtx/                RTSP/HLS/WebRTC broker configuration
scripts/demo_events.py   Synthetic dashboard demo (no GPU)
docker-compose.yml       PostgreSQL + API + MediaMTX
```

## 9. Troubleshooting

- `docker compose ps` and `docker compose logs -f api postgres mediamtx`
- API health should return `{"status":"ok","database":"connected"}`.
- If the UI says backend unavailable, confirm API is on port 8000 and browser can reach it.
- If FFmpeg cannot publish, check MediaMTX logs and port 8554; use `-re` for real-time pacing.
- DeepStream element or `pyds` import errors indicate the SDK/runtime environment is not configured; do not try to fix these by installing random pip packages into a normal Windows Python environment.
- If no vehicle events are generated, check RTSP access, model/parser/class IDs, tracker config, and the configured counting line.

## 10. Known limitations / next production steps

- Model weights and TensorRT engines are not included; supply a licensed model compatible with your GPU/DeepStream version.
- SGIE colour classification requires a separately trained/exported classifier; HSV fallback is only an approximate attribute estimator.
- The sample uses a single stream and a horizontal line; production should support multiple camera IDs/lines, track expiry, reconnect handling, auth, retention and monitoring.
- The dashboard currently uses 2-second polling; WebSocket/SSE can replace polling for lower latency.
- HLS is exposed by MediaMTX; the dashboard currently focuses on analytics and does not embed the optional live player.

## Assignment walkthrough checklist

1. Introduce yourself and explain the four objectives.
2. Show the architecture diagram above.
3. Walk through `make_pipeline`, `tracker_probe`, the tracker-ID crossing condition, colour metadata/fallback, and asynchronous API queue.
4. Show MediaMTX receiving an FFmpeg RTSP stream, then show DeepStream on a supported NVIDIA system.
5. Show PostgreSQL records through the API and the React dashboard updating.
6. If only the synthetic demo is available on your laptop, explicitly label it as UI/API demo and explain that actual DeepStream inference is run on the NVIDIA host.
