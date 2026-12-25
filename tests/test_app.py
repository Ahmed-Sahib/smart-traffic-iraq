"""Dashboard integration checks using Streamlit's real script runner.

Model accuracy belongs to the separate real-inference verification. These tests
check presentation controls, state transitions, and result rendering without a
network connection or a GPU.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from traffic_ai.detection import AnalysisResult, VideoInfo


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"


def widget(elements, label):
    return next(element for element in elements if element.label == label)


def assert_clean(app):
    assert not app.exception, "\n".join(str(item.value) for item in app.exception)


def navigate(app, destination):
    widget(app.radio, "Workspace").set_value(destination).run()
    assert_clean(app)
    return app


@pytest.fixture
def dashboard():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert_clean(app)
    return app


def test_all_workspaces_render_with_explicit_data_sources(dashboard):
    assert dashboard.session_state.live_sim.time == 0
    assert any("SIMULATED DATA" in item.value for item in dashboard.markdown)
    for destination, heading in (
        ("Video intelligence", "Turn traffic video into observations"),
        ("Controller comparison", "Fixed timing versus adaptive intelligence"),
        ("Project guide", "AI-Powered Smart Traffic Management System for Iraq"),
        ("Live intersection", "Intersection control room"),
    ):
        navigate(dashboard, destination)
        assert any(heading in item.value for item in dashboard.subheader)
        if destination == "Video intelligence":
            assert widget(dashboard.button, "Analyze video").disabled
            assert any("ACTUAL VIDEO DETECTIONS" in item.value for item in dashboard.markdown)


def test_step_start_pause_and_reset_change_the_actual_simulation(dashboard):
    widget(dashboard.button, "Step +5 s").click().run()
    assert_clean(dashboard)
    assert dashboard.session_state.live_sim.time == pytest.approx(5)
    widget(dashboard.button, "Start").click().run()
    assert_clean(dashboard)
    assert dashboard.session_state.running is True
    running_time = dashboard.session_state.live_sim.time
    assert running_time > 5
    assert widget(dashboard.button, "Step +5 s").disabled
    widget(dashboard.button, "Pause").click().run()
    assert_clean(dashboard)
    assert dashboard.session_state.running is False
    assert dashboard.session_state.live_sim.time == pytest.approx(running_time)
    widget(dashboard.button, "Reset").click().run()
    assert_clean(dashboard)
    assert dashboard.session_state.live_sim.time == 0
    assert dashboard.session_state.live_sim.metrics()["arrivals"] == 0


def test_modes_reset_fairly_and_manual_requests_follow_clearance(dashboard):
    widget(dashboard.button, "Step +5 s").click().run()
    original_arrivals = dashboard.session_state.live_sim.arrivals
    widget(dashboard.selectbox, "Control strategy").set_value("Fixed-time automatic").run()
    assert_clean(dashboard)
    assert dashboard.session_state.live_sim.time == 0
    assert dashboard.session_state.live_sim.signal.mode == "fixed"
    assert dashboard.session_state.live_sim.arrivals == original_arrivals
    widget(dashboard.selectbox, "Control strategy").set_value("Manual phase requests").run()
    assert_clean(dashboard)
    assert dashboard.session_state.live_sim.signal.mode == "manual"
    widget(dashboard.button, "Request East / West green").click().run()
    assert_clean(dashboard)
    signal = dashboard.session_state.live_sim.signal
    assert signal.phase == "NS"
    assert signal.stage == "green"
    assert signal.pending_phase == "EW"
    for _ in range(2):
        widget(dashboard.button, "Step +5 s").click().run()
        assert_clean(dashboard)
    signal = dashboard.session_state.live_sim.signal
    assert signal.stage == "yellow"
    assert signal.phase == "NS"
    widget(dashboard.button, "Step +5 s").click().run()
    assert_clean(dashboard)
    signal = dashboard.session_state.live_sim.signal
    assert signal.phase == "EW" and signal.stage == "green"
    assert signal.snapshot()["colors"] == {
        "North": "red", "East": "green", "South": "red", "West": "green"
    }
    widget(dashboard.selectbox, "Control strategy").set_value("Adaptive automatic").run()
    assert_clean(dashboard)
    assert dashboard.session_state.live_sim.signal.mode == "adaptive"
    assert dashboard.session_state.live_sim.time == 0


def test_comparison_executes_a_paired_experiment_and_exposes_exports(dashboard):
    navigate(dashboard, "Controller comparison")
    widget(dashboard.button, "Run fair comparison").click().run()
    assert_clean(dashboard)
    result = dashboard.session_state.comparison
    assert result.fixed.arrivals == result.adaptive.arrivals
    assert result.fixed.time == result.adaptive.time == dashboard.session_state.sim_config.duration
    assert len(dashboard.dataframe[0].value) == 2
    assert len(dashboard.get("plotly_chart")) == 3
    labels = {item.proto.label for item in dashboard.get("download_button")}
    assert {"Download comparison summary", "Download complete experiment history"} <= labels
    assert len(dashboard.metric) == 3


def test_settings_reject_invalid_bounds_and_apply_valid_parameters(dashboard):
    original_config = dashboard.session_state.sim_config
    widget(dashboard.slider, "Minimum green (s)").set_value(30)
    widget(dashboard.slider, "Maximum green (s)").set_value(15)
    widget(dashboard.button, "Apply & reset experiment").click().run()
    assert_clean(dashboard)
    assert any("Maximum green" in item.value for item in dashboard.error)
    assert dashboard.session_state.sim_config == original_config
    widget(dashboard.slider, "Minimum green (s)").set_value(5)
    widget(dashboard.slider, "Maximum green (s)").set_value(15)
    widget(dashboard.slider, "Fixed green (s)").set_value(25)
    widget(dashboard.button, "Apply & reset experiment").click().run()
    assert_clean(dashboard)
    assert any("Fixed green" in item.value for item in dashboard.error)
    widget(dashboard.slider, "Fixed green (s)").set_value(10)
    widget(dashboard.number_input, "Random seed").set_value(99)
    widget(dashboard.select_slider, "Experiment duration (s)").set_value(120)
    widget(dashboard.button, "Apply & reset experiment").click().run()
    assert_clean(dashboard)
    assert not dashboard.error
    config = dashboard.session_state.sim_config
    assert config.signal_config.min_green == 5
    assert config.signal_config.max_green == 15
    assert config.signal_config.fixed_green == 10
    assert config.seed == 99 and config.duration == 120
    assert dashboard.session_state.live_sim.time == 0


def _result_fixture():
    """Explicit test observations, used only to exercise the presentation layer."""
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    info = VideoInfo(64, 48, 10.0, 20, 2.0, frame)
    per_lane = pd.DataFrame([
        {"lane": "Lane 1", "occupancy": 2, "capacity": 12, "density": 2 / 12,
         "congestion": "Low", "unique_vehicles": 2, "peak_occupancy": 2, "average_occupancy": 1.5},
        {"lane": "Lane 2", "occupancy": 1, "capacity": 12, "density": 1 / 12,
         "congestion": "Low", "unique_vehicles": 1, "peak_occupancy": 1, "average_occupancy": 1.0},
    ])
    timeline = pd.DataFrame([
        {"time_s": time, "frame": int(time * 10 + 1), "lane": lane,
         "vehicles": vehicles, "density": vehicles / 12, "congestion": "Low",
         "unique_count": vehicles, "total_vehicles": 3, "unique_total": 3}
        for time in (0.0, 1.0)
        for lane, vehicles in (("Lane 1", 2), ("Lane 2", 1))
    ])
    return AnalysisResult(info, 20, {"car": 2, "motorcycle": 0, "bus": 1, "truck": 0},
                          per_lane, timeline, frame, warnings=["Test observation fixture"])


def test_uploaded_video_analysis_render_replay_and_clear(dashboard, monkeypatch, tmp_path):
    """Use a real encoded upload and mocked inference to verify the UI pipeline.

    Streamlit's testing API does not expose a file-upload value setter. Patch the
    upload boundary and model call; decoding, calibration, controls, outputs and
    session-state cleanup still run in the actual app.
    """
    import streamlit
    import traffic_ai.detection as detection

    video_path = tmp_path / "dashboard-test.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    upload = BytesIO(video_path.read_bytes())
    upload.name = "dashboard-test.avi"
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: upload if kwargs.get("key") == "traffic_upload_0" else None)
    model_path = ROOT / "models" / "yolov8n.pt"
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: True if path == model_path else original_exists(path))
    calls = []

    def fake_analyze(path, lanes, config, progress_callback):
        calls.append((path, lanes, config))
        progress_callback(20, 20, np.zeros((48, 64, 3), dtype=np.uint8))
        return _result_fixture()

    monkeypatch.setattr(detection, "analyze_video", fake_analyze)
    navigate(dashboard, "Video intelligence")
    assert not widget(dashboard.button, "Analyze video").disabled
    widget(dashboard.button, "Analyze video").click().run()
    assert_clean(dashboard)
    assert len(calls) == 1 and len(calls[0][1]) == 4
    stored_upload = Path(dashboard.session_state.video_path)
    assert stored_upload.exists()
    assert dashboard.session_state.video_result.unique_total == 3
    assert {item.label: str(item.value) for item in dashboard.metric} == {
        "Car": "2", "Motorcycle": "0", "Bus": "1", "Truck": "0"
    }
    assert dashboard.dataframe
    assert dashboard.get("plotly_chart")
    download_labels = {item.proto.label for item in dashboard.get("download_button")}
    assert {"Download lane results", "Download video timeline", "Download analysis metadata"} <= download_labels
    sample = widget(dashboard.slider, "Observed frame sample")
    sample.set_value(0).run()
    assert_clean(dashboard)
    assert any("Observed timestamp" in item.value for item in dashboard.caption)
    widget(dashboard.button, "Clear video results and uploaded file").click().run()
    assert_clean(dashboard)
    assert "video_result" not in dashboard.session_state
    assert not stored_upload.exists()
    assert widget(dashboard.button, "Analyze video").disabled

