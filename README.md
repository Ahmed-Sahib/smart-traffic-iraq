# AI-Powered Smart Traffic Management System for Iraq

A complete English-language university AI application for exploring congestion reduction through pretrained vehicle detection and adaptive signal timing. Built with **Python, pretrained YOLOv8n, OpenCV, Pandas, Streamlit, and Plotly**. This is a simulation and academic prototype, not a physical traffic controller.

## Windows quick start

1. Install **64-bit Python 3.12** from [python.org](https://www.python.org/downloads/windows/) and enable **Add Python to PATH**. Python 3.10+ is supported by the project; Python 3.12 is the verified environment.
2. Double-click **`start_windows.bat`** from this folder. It creates a local `.venv`, installs dependencies, downloads the official pretrained `yolov8n.pt`, and starts the dashboard.
3. Open the local URL printed by the launcher if the browser does not open automatically (usually **http://localhost:8501**; the launcher chooses the next free port if needed). Keep the terminal open; press **Ctrl+C** to stop.

An internet connection is needed for first-time dependency/model downloads. The simulation runs without a model, camera, account, API key, or custom training. After installation, the demo and locally downloaded video model work offline. In the current workspace the environment and checkpoint are installed already.

Manual PowerShell setup:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-compile -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --server.port 8501
```

No PowerShell activation policy change is necessary: these commands call the virtual environment directly. `requirements.txt` contains compatible version ranges; `requirements-lock.txt` records the versions used for verification.

## Dashboard features

- **Live intersection:** an animated four-way junction, modeled cars/motorcycles/buses/trucks, demand density, queue counts, working signal heads, phase timers, stopped waiting time, exit throughput, and live charts. Start, pause, step, reset, change speed, and export history.
- **Automatic and manual control:** demand-based adaptive timing, a traditional fixed timing baseline, and manual NS/EW phase requests. Changing strategy resets the simulation to the same seeded arrivals.
- **Video intelligence:** upload MP4/AVI/MOV/MKV/M4V, preview and calibrate up to eight lane rectangles, map camera lanes to compass approaches, select capacity/confidence/resolution/frame limit, run pretrained YOLOv8n with ByteTrack, inspect annotated frames and charts, and export measured results.
- **Observed-demand replay:** pass measured lane occupancy through the same safe signal controller to inspect academic recommendations at video sample timestamps. These are advisory states, not measured signals or video vehicle motion.
- **Controller comparison:** fixed and adaptive controllers receive one identical generated arrival schedule. Display average waiting time, time-average/final/maximum queue, exited throughput, arrivals, unserved vehicles, and full comparison charts/CSV exports.
- **Project guide:** presentation sequence, AI explanation, data provenance, assumptions, and active settings.

All buttons perform their displayed action. Uploaded-video analysis runs on the CPU for portable Windows operation. Default analysis processes the first 300 consecutive frames; increase the limit for longer clips. Every frame is tracked (chart samples are less frequent), preserving temporal tracking continuity. The UI explicitly reports partial-video analysis.

## Recommended university demonstration

1. Start **Live intersection**, use the illustrative Baghdad evening scenario, and discuss queues, density, and signal transitions.
2. Show fixed, adaptive, and manual control. Request the opposing phase and observe minimum green → yellow → all-red → opposing green.
3. Run **Controller comparison** with the same seed. Explain the metric definitions and why performance depends on arrival conditions.
4. Upload a short real traffic clip in **Video intelligence**. Calibrate regions to the actual camera perspective; the default vertical strips are examples, not automatic road calibration.
5. Analyze, inspect IDs and lane occupancy, replay advisory signal states, and download CSVs for the report.

The Baghdad, Basra, and Mosul labels describe illustrative demand scenarios. They are **not measurements or claims about traffic in those cities**. A bus-image test clip, if present in ignored local verification artifacts, is a derived inference fixture and is not real traffic footage.

## How counting and density work

YOLOv8n is pretrained on COCO. Only class IDs **2 car, 3 motorcycle, 5 bus, and 7 truck** are used. A fresh model/tracker is created for every analysis, while `persist=True` retains ByteTrack identity between consecutive frames within that video. Explicit `lap` installation prevents a runtime tracker dependency download.

- Global counts use a set of confirmed tracker IDs. One persistent ID contributes once, even if it is visible in hundreds of frames. A track's first detected class is retained.
- Cumulative lane counts attribute a track to its first observed configured lane; moving to another lane updates occupancy without another cumulative count.
- The bottom centre of the detection bounding box assigns occupancy to a region. Outside-region detections can contribute global counts but do not inflate a lane. Shared borders/overlaps resolve in configuration order, preventing double occupancy assignment.
- Unconfirmed detections contribute instantaneous occupancy and are excluded from unique-track totals.
- **Video density = vehicles currently observed in a lane ROI / configured lane capacity.** This is an occupancy proxy, not calibrated vehicles/km. Values can exceed 100% in overload. Low <35%, Moderate 35–<70%, High ≥70%.
- **Simulation controller demand = (queued + approaching vehicles) / reference approach capacity.** The controller anticipates vehicles approaching the stop line.
- Observed-demand replay aggregates occupancy and capacity across all camera lanes mapped to an approach. Samples apply forward in time until the next sample; future observations are not used in earlier intervals.

Long occlusions, camera cuts, class errors, or track fragmentation can produce duplicate physical-vehicle counts. No perfect re-identification is claimed. Position regions, confidence, lighting, viewpoint, and pretrained-model domain coverage affect accuracy. This project needs no custom model training.

## Safe academic signal logic

`SignalController` is a finite-state machine with compatible straight-through **North/South** and **East/West** phases. Every change follows **green → yellow → all-red → opposing green**. Vehicles depart the stop line only on green.

Default settings: minimum green **8 s**, maximum green **40 s**, fixed baseline green **25 s**, yellow **3 s**, and all-red **1 s**. UI timing changes are validated before applying. Adaptive green target:

```text
min_green + (max_green - min_green) × current_phase_demand / total_demand
```

The target is continuously reevaluated, with special handling for an empty phase, hard green bounds, and a maximum-red deadline that reserves clearance time. With no opposing demand, green can extend to its configured maximum. Manual requests use the same bounds and transitions; a request never instantly turns the opposing phase green. The countdown during adaptive green is an estimate until the next timing decision, while clearance countdowns are exact.

This is a transparent **demand-based control heuristic**, not a trained reinforcement learning policy. The AI component is pretrained computer vision. No connection to signal hardware exists. Turning conflicts, pedestrians, emergency priority, actual road geometry, blocked downstream links, and multi-junction network control are outside this model.

## Fair comparison and metric definitions

Vehicles arrive according to seeded independent exponential inter-arrival times per approach, with an illustrative mix of vehicle classes. They approach for six seconds, queue if required, discharge with the same configured headway on green, then travel four seconds to the modeled exit. The animation displays the nearest six queued vehicles per approach; queue badges and metrics include the entire queue. Excess demand is retained, never silently dropped.

`run_comparison` generates one arrival schedule and passes it unchanged to both controllers. Both use identical signal clearances, capacity, headway, initial phase, and finite time horizon. Only timing strategy differs. Improvement is calculated from results; it is not guaranteed or hard-coded. At a finite horizon, unfinished vehicles are explicitly included in accounting.

| Metric | Definition |
|---|---|
| Average waiting time | Sum of all accrued stopped queue time / all arrived vehicles, including unfinished vehicles |
| Mean served wait | Stopped time of vehicles that departed the stop line / stop-line departures |
| Average queue length | Integral of total queued vehicles over time / elapsed experiment time |
| Final / maximum queue | Total queued at the horizon / greatest observed total queue |
| Throughput | Vehicles that reached the outgoing boundary (completed exits) |
| Stop-line departures | Served vehicles including those still crossing/exiting |
| Unserved | Arrived vehicles still approaching or queued |
| Unfinished | All arrivals that have not yet exited |

Accounting: **arrivals = exited throughput + still exiting + unserved**. Waiting excludes free travel time. Video mode does not invent waiting time, true intersection queues, or throughput from arbitrary camera observations.

## Project structure

```text
app.py                        Streamlit navigation, controls, charts, and exports
traffic_ai/
  signals.py                  Safe adaptive/fixed/manual finite-state controller
  simulation.py               Seeded vehicle arrivals, motion, queues, and comparison
  detection.py                OpenCV video IO, pretrained YOLOv8 + ByteTrack, counting
  lanes.py                    Validated normalized lane geometry and density levels
  analytics.py                Measured occupancy charts and causal signal replay
  visuals.py                  Animated SVG intersection and signal cards
  styles.py                   Dashboard visual design and chart theme
scripts/download_model.py     Official checkpoint download
scripts/launch.py             Local port selection and browser startup
tests/                        Controller, conservation, tracking, UI, and replay checks
.streamlit/config.toml        Theme, upload size, and local server defaults
requirements.txt              Compatible Python dependency ranges
requirements-lock.txt         Verified exact environment
start_windows.bat             Windows install and launch entry point
models/yolov8n.pt              Downloaded pretrained checkpoint (Git-ignored)
data/uploads/                 Content-addressed local uploaded videos (Git-ignored)
data/outputs/                 Optional analysis outputs (Git-ignored)
```

## Validation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q app.py traffic_ai scripts
.\.venv\Scripts\python.exe -m pip check
```

Tests cover conflicting greens, minimum/maximum green, clearance order, bounded red time, safe manual requests, large time steps, deterministic shared arrivals, no hidden vehicle drops, completed-exit accounting, queue/wait integration, tracking-ID deduplication, lane assignment, class filtering, partial analysis, observed replay, and Streamlit workflows. Actual pretrained-model inference and browser inspection are recorded in `VALIDATION.md`. Unit tests use synthetic observations to exercise all four classes deterministically; they do not represent a field accuracy evaluation.

## Troubleshooting and local files

- **Missing model / network unavailable:** the demo still works. Retry the dashboard download button or `scripts/download_model.py`. You may copy the official `yolov8n.pt` to `models/` manually.
- **Corrupt model:** remove the incomplete file in `models/` and rerun the download script.
- **No detections:** use a clear traffic clip, align regions with vehicle bottom centres, reduce confidence modestly, or increase inference size. A zero count is a valid result, not a trigger to substitute demo data.
- **Video will not open:** transcode to a standard H.264 MP4 or supported AVI. OpenCV reports unreadable files in the UI.
- **Analysis takes time:** CPU inference processes every frame. Start with 300 frames at 320 or 640 resolution. The progress bar shows work completed.
- **Port occupied:** stop an earlier run with Ctrl+C, or launch with `--server.port 8502` and open that port.
- **Dependency conflicts:** use this project's `.venv`, not system packages. For exact reproduction, install with `-r requirements-lock.txt` in a fresh Python 3.12 environment.
- **Uploads:** videos stay locally under `data/uploads/`, and results stay in the Streamlit session. The clear-results button removes the analyzed upload and resets the uploader. Remove other locally uploaded clips from that folder when no longer needed. No uploads are sent to an AI API.

## Primary technical references

- [Ultralytics YOLOv8 model documentation](https://docs.ultralytics.com/models/yolov8/)
- [Ultralytics persistent multi-object tracking and ByteTrack](https://docs.ultralytics.com/modes/track/)
- [Official pretrained YOLOv8n checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)
- [Streamlit fragments and timed dashboard updates](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment)
- [Streamlit application testing](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)
- [OpenCV video capture documentation](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)

Third-party packages, model weights, and test assets retain their respective licenses. Review upstream terms for any distribution beyond this academic prototype.
