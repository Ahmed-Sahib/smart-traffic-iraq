# Validation record

Verified on Windows with Python 3.12.2 on 1 December 2026. Exact installed packages are recorded in `requirements-lock.txt`. The official pretrained YOLOv8n checkpoint is installed locally at `models/yolov8n.pt` (6,549,796 bytes).

## Automated checks

**43 tests passed** in the complete suite (`python -m pytest -q`, 6.87 seconds). `pip check` reported **No broken requirements found**. Application, modules, and scripts passed Python compilation.

| Area | Verification |
|---|---|
| Signals | No opposing greens; minimum/maximum green; yellow and all-red order; manual requests and reversals; bounded red; invalid settings; large time steps |
| Simulation | Identical seeded arrival schedules; conservation with no dropped vehicles; accrued waiting includes unfinished traffic; exited-throughput accounting; fractional steps; empty/balanced/asymmetric demand across seeds |
| Video accounting | All four required COCO classes; person filtering; persistent-ID deduplication through class/lane changes and temporary disappearance; unconfirmed detection handling; valid regions and shared boundaries; real OpenCV decoding and partial-frame analysis |
| Video analytics | Per-lane chart pivot; occupancy/capacity aggregation; causal signal replay without future-data lookahead |
| Dashboard | Four workspaces; Start/Pause/Step/Reset; all three control strategies; safe manual phase requests; invalid and valid settings; paired comparison charts and exports; encoded upload, result rendering, replay, exports, and upload deletion |

The six dashboard integration tests use Streamlit's real script runner. The upload test supplies a real encoded AVI at the uploader boundary and mocks only model inference, making the test portable and offline. Actual pretrained-model inference was checked separately below. Streamlit's test runner required normal local loopback/socket access on this managed Windows environment.

## Actual pretrained-model inference

Processed 90 consecutive frames of real traffic footage from the [Roboflow Supervision sample assets](https://supervision.roboflow.com/assets/) ([video source](https://media.roboflow.com/supervision/video-examples/vehicles.mp4)). The verification clip was resized to 1280×720 and retained its 25 FPS timing. YOLOv8n/ByteTrack produced **13 distinct tracker IDs: 8 car, 2 bus, and 3 truck detections**. These are model outputs, not manually verified ground-truth labels or an accuracy claim. No motorcycle occurred in these outputs; motorcycle class handling is covered by deterministic detection tests.

With one configured whole-frame road ROI of capacity 20, final occupancy was 3 (density 15%) and peak occupancy was 7. The annotated MP4 reopened with all 90 frames at 25 FPS. Annotated frame labels, boxes, confidence, and IDs were visually inspected. Lane results, timeline CSV, and metadata JSON exports succeeded.

An independent 24-frame derived test clip from the [official Ultralytics bus image](https://ultralytics.com/images/bus.jpg) was analyzed twice. Each fresh analysis counted **one bus**, demonstrating persistent counting within each run and isolated tracker state between runs. This derived fixture is a slightly translated still image, not real traffic footage.

Downloaded media and detailed inference artifacts are local, ignored test data under `.cache/verification/`, including `attribution.json`, `inference_report.json`, `traffic_annotated.jpg`, and `traffic_annotated.mp4`. Third-party sample media is not bundled into the project source or presented as Iraqi traffic data.

## Reproducible default demonstration

600-second experiment, seed 42, illustrative arrival rates North 18 / East 5 / South 16 / West 6 vehicles per minute. Both strategies received the identical 426-arrival schedule, the same road headway, and the same safety clearances.

| Metric | Fixed time | Adaptive |
|---|---:|---:|
| Mean accumulated wait, all arrivals (s) | 48.26 | 9.48 |
| Time-average queue (vehicles) | 34.27 | 6.73 |
| Final queue (vehicles) | 52 | 5 |
| Completed-exit throughput (vehicles) | 365 | 414 |
| Unserved at horizon | 57 | 10 |
| Still exiting at horizon | 4 | 2 |

These are synthetic experiment outcomes. They do not predict real Iraqi intersection performance. Other demand patterns can produce less improvement or worse adaptive performance.

## Windows startup and browser checks

Executed `start_windows.bat`: dependency checks completed, the installed model was reused, the launcher selected free loopback port **8502**, and Streamlit returned **ok** from `/_stcore/health`. An existing application on port 8501 was preserved. The first-run email prompt is explicitly disabled in project configuration. The server remains running locally.

Browser inspection confirmed the English dashboard, actual live simulation progression, signal heads and timers, lane density, charts, comparison results, and video calibration controls. Final integration tests passed after fixing strategy-widget state and immediate Start/Pause display. The responsive intersection uses Streamlit's content-sized iframe.

An additional browser-automation file chooser attempt stalled in the automation bridge, so that single manual upload check was not completed. Upload/result/replay/cleanup behavior was verified through Streamlit integration tests; real decoding, tracking, and export behavior was verified with the actual-model pipeline. This record distinguishes those verification methods explicitly.

No field calibration, Iraqi dataset accuracy study, hardware integration, or deployment as a real traffic controller was performed. The dashboard identifies simulation and video-derived results separately.
