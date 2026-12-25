"""English presentation dashboard for an academic smart traffic prototype."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from traffic_ai.signals import SignalConfig, SignalController
from traffic_ai.simulation import SimulationConfig, TrafficSimulation, run_comparison
from traffic_ai.styles import APP_CSS, hero_html, chart_layout
from traffic_ai.visuals import render_intersection, render_signal_cards
from traffic_ai.lanes import Lane, default_lanes, validate_lanes
from traffic_ai.detection import AnalysisConfig, analyze_video, inspect_video, download_model
from traffic_ai.analytics import occupancy_timeline, replay_observed_signals

ROOT = Path(__file__).resolve().parent
DIRECTIONS = ("North", "East", "South", "West")
PALETTE = {"North": "#2dd4bf", "East": "#60a5fa", "South": "#a78bfa", "West": "#fbbf24"}
PRESETS = {
    "Baghdad · evening peak": (18, 5, 16, 6),
    "Basra · balanced flow": (10, 10, 10, 10),
    "Mosul · east–west peak": (5, 19, 6, 17),
    "Quiet intersection": (3, 2, 3, 2),
}

st.set_page_config(page_title="Iraq Smart Traffic | AI Lab", page_icon="🚦", layout="wide")
st.markdown(APP_CSS, unsafe_allow_html=True)


def badge(text: str, kind: str = "demo") -> None:
    st.markdown(f'<span class="source-badge {kind}">{html.escape(text)}</span>', unsafe_allow_html=True)


def section(eyebrow: str, title: str, description: str = "") -> None:
    st.markdown(f'<div class="section-eyebrow">{html.escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.subheader(title)
    if description:
        st.caption(description)


def line_chart(frame: pd.DataFrame, x: str, columns: list[str], title: str, y_title: str = "Vehicles") -> None:
    fig = go.Figure()
    for i, col in enumerate(columns):
        if col in frame:
            name = "Average wait" if col == "average_wait" else col.removeprefix("queue_")
            fig.add_trace(go.Scatter(x=frame[x], y=frame[col], name=name, mode="lines", line=dict(width=2.5, color=list(PALETTE.values())[i % 4])))
    fig.update_layout(**chart_layout(title), xaxis_title="Simulation time (s)" if x == "time" else "Video time (s)", yaxis_title=y_title)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def new_simulation(mode: str | None = None) -> None:
    if mode is None:
        mode = st.session_state.get("live_mode", "adaptive")
    st.session_state.live_sim = TrafficSimulation(st.session_state.sim_config, mode=mode)
    st.session_state.running = False
    st.session_state.live_mode = mode


if "sim_config" not in st.session_state:
    st.session_state.sim_config = SimulationConfig(duration=600, seed=42, arrival_rates=dict(zip(DIRECTIONS, PRESETS[next(iter(PRESETS))])))
    new_simulation()

with st.sidebar:
    st.markdown('<div class="brand-mark">▦ <span>IRAQ</span> / TRAFFIC AI</div>', unsafe_allow_html=True)
    st.caption("UNIVERSITY RESEARCH PROJECT")
    page = st.radio("Workspace", ["Live intersection", "Video intelligence", "Controller comparison", "Project guide"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Simulation settings**")
    preset = st.selectbox("Demand scenario", list(PRESETS), key="scenario")
    with st.form("simulation_settings"):
        st.caption("Illustrative scenarios; these are not measured city traffic data.")
        rates = {}
        for direction, value in zip(DIRECTIONS, PRESETS[preset]):
            rates[direction] = st.number_input(f"{direction} arrivals / minute", 0, 60, value, key=f"rate_{preset}_{direction}")
        seed = st.number_input("Random seed", 0, 1_000_000, 42)
        duration = st.select_slider("Experiment duration (s)", [120, 300, 600, 900, 1800], value=600)
        with st.expander("Signal timing & road capacity"):
            minimum = st.slider("Minimum green (s)", 5, 30, 8)
            maximum = st.slider("Maximum green (s)", 15, 90, 40)
            fixed = st.slider("Fixed green (s)", 5, 90, 25)
            yellow = st.slider("Yellow clearance (s)", 2, 6, 3)
            all_red = st.slider("All-red clearance (s)", 1, 4, 1)
            headway = st.slider("Discharge headway (s / vehicle)", 1.0, 4.0, 2.0, .5)
        apply = st.form_submit_button("Apply & reset experiment", width="stretch")
    if apply:
        if maximum < minimum:
            st.error("Maximum green must be at least minimum green.")
        elif not minimum <= fixed <= maximum:
            st.error("Fixed green must be within the minimum and maximum green bounds.")
        else:
            signals = SignalConfig(min_green=minimum, max_green=maximum, fixed_green=fixed, yellow=yellow, all_red=all_red, max_red=2 * maximum + yellow + all_red)
            st.session_state.sim_config = SimulationConfig(duration=duration, seed=int(seed), arrival_rates=rates, signal_config=signals, headway=headway)
            new_simulation()
            st.session_state.pop("comparison", None)
            st.success("Experiment reset with the new settings.")
    st.divider()
    st.markdown('<div class="sidebar-note">ACADEMIC PROTOTYPE<br><span>Simulation and decision support.<br>No connection to physical signals.</span></div>', unsafe_allow_html=True)

st.markdown(hero_html(), unsafe_allow_html=True)


def live_page() -> None:
    badge("SIMULATED DATA · SEEDED DEMONSTRATION")
    section("01 / OPERATIONS", "Intersection control room", "Watch vehicle queues respond to safe adaptive signals. Press Start to run the animated demonstration.")
    left, right = st.columns([2, 1])
    with left:
        mode_label = st.selectbox("Control strategy", ["Adaptive automatic", "Fixed-time automatic", "Manual phase requests"], key="control_strategy")
    with right:
        speed = st.select_slider("Simulation speed", options=[1, 2, 4, 8], value=2, format_func=lambda x: f"{x}×")
    mode = {"Adaptive automatic": "adaptive", "Fixed-time automatic": "fixed", "Manual phase requests": "manual"}[mode_label]
    if mode != st.session_state.live_mode:
        new_simulation(mode)
        st.info("The demonstration was reset so the selected strategy starts from the same arrival schedule.")

    @st.fragment(run_every=.5)
    def live_panel() -> None:
        sim = st.session_state.live_sim
        buttons = st.columns([1, 1, 1, 2])
        def toggle_running():
            st.session_state.running = not st.session_state.running
        buttons[0].button("Completed" if sim.finished else "Pause" if st.session_state.running else "Start", on_click=toggle_running, disabled=sim.finished, type="primary", width="stretch", key="run_live")
        if buttons[1].button("Step +5 s", disabled=st.session_state.running or sim.finished, width="stretch"):
            sim.step(5)
        buttons[2].button("Reset", on_click=new_simulation, width="stretch")
        manual_phase = None
        if mode == "manual":
            requests = st.columns(2)
            if requests[0].button("Request North / South green", width="stretch"):
                manual_phase = "NS"
            if requests[1].button("Request East / West green", width="stretch"):
                manual_phase = "EW"
            st.caption("Requests respect minimum green, yellow, and all-red clearance. Maximum green forces a safe phase change.")
        if manual_phase:
            sim.step(.1, manual_phase=manual_phase)
        if st.session_state.running:
            sim.step(.5 * speed)
        snapshot = sim.snapshot()
        if snapshot["time"] >= st.session_state.sim_config.duration:
            st.session_state.running = False
        metrics = snapshot["metrics"]
        cols = st.columns(4)
        cols[0].metric("Average waiting time", f'{metrics["average_wait"]:.1f} s', help="Accumulated stopped time divided by all vehicles that have arrived, including vehicles still waiting.")
        cols[1].metric("Vehicles in queue", f'{sum(snapshot["queues"].values()):,}')
        cols[2].metric("Vehicle throughput", f'{metrics["throughput"]:,}', help="Vehicles that have exited the modeled intersection.")
        cols[3].metric("Simulation clock", f'{snapshot["time"]:.0f} / {st.session_state.sim_config.duration} s')
        canvas, lanes = st.columns([2.15, 1])
        with canvas:
            st.iframe(render_intersection(snapshot), height="content", alt="Animated simulated traffic intersection")
        with lanes:
            st.markdown("**Approach density**")
            st.caption("Queued + approaching vehicles / reference capacity of 20 per approach. This is the demand used by the adaptive controller.")
            for direction in DIRECTIONS:
                queue = snapshot["queues"][direction]
                approaching = sum(v["approach"] == direction and v["state"] == "approaching" for v in snapshot["vehicles"])
                density = (queue + approaching) / st.session_state.sim_config.queue_capacity
                level = "Low" if density < .35 else "Moderate" if density < .7 else "High"
                st.markdown(f"**{direction}** · {queue} queued · {approaching} approaching · {level}")
                st.progress(min(1.0, density), text=f"{density:.0%} of reference capacity")
            signal = snapshot["signal"]
            st.caption(f'Phase {signal["phase"]} · {signal["stage"].replace("_", " ")} · {signal["remaining"]:.1f} s to decision / transition')
            if signal.get("pending_phase"):
                st.info(f'Pending request: {signal["pending_phase"]}')
        st.markdown(render_signal_cards(snapshot), unsafe_allow_html=True)
        mix = metrics["class_counts"]
        st.caption("Simulated vehicle arrivals · " + " / ".join(f"{kind.capitalize()}: {mix[kind]}" for kind in ("car", "motorcycle", "bus", "truck")))
        history = pd.DataFrame(sim.history)
        if not history.empty:
            chart_cols = st.columns(2)
            with chart_cols[0]:
                queue_columns = [f"queue_{d}" for d in DIRECTIONS]
                line_chart(history, "time", queue_columns, "Live queue by approach")
            with chart_cols[1]:
                line_chart(history, "time", ["average_wait"], "Average accumulated waiting time", "Seconds / arrived vehicle")
        with st.expander("Vehicle accounting & experiment details"):
            st.json({"metrics": metrics, "arrival_rates_per_minute": st.session_state.sim_config.arrival_rates, "seed": st.session_state.sim_config.seed, "source": "Simulation; no uploaded video is used in this view"})
            if not history.empty:
                st.download_button("Download live simulation CSV", history.to_csv(index=False), "live_simulation.csv", "text/csv")
    live_panel()


def lane_editor() -> tuple[list[Lane], dict[str, str]] | None:
    st.markdown("**Calibrate the camera lanes**")
    st.caption("Each rectangle is a lane region of interest. Coordinates are fractions of the frame (0–1). The bottom centre of each vehicle box determines its lane. Use non-overlapping regions; overlaps and shared edges are assigned to the first configured lane. Compass mapping is your configuration, not a camera inference.")
    initial = pd.DataFrame([{"Lane": f"Lane {i+1}", "Approach": d, "Left": i / 4, "Top": 0.0, "Right": (i + 1) / 4, "Bottom": 1.0, "Capacity": 12} for i, d in enumerate(DIRECTIONS)])
    edited = st.data_editor(initial, key="lane_editor", hide_index=True, num_rows="dynamic", width="stretch", column_config={"Approach": st.column_config.SelectboxColumn(options=list(DIRECTIONS), required=True), **{x: st.column_config.NumberColumn(min_value=0., max_value=1., step=.01) for x in ("Left", "Top", "Right", "Bottom")}, "Capacity": st.column_config.NumberColumn(min_value=1, max_value=200, step=1)})
    lanes, mapping = [], {}
    try:
        for _, row in edited.iterrows():
            x1, y1, x2, y2 = (float(row[k]) for k in ("Left", "Top", "Right", "Bottom"))
            if x1 >= x2 or y1 >= y2:
                raise ValueError("Every rectangle needs Left < Right and Top < Bottom.")
            lane = Lane(str(row["Lane"]).strip(), ((x1, y1), (x2, y1), (x2, y2), (x1, y2)), int(row["Capacity"]))
            lanes.append(lane)
            if row["Approach"] not in DIRECTIONS:
                raise ValueError("Choose a compass approach for every lane.")
            mapping[lane.name] = row["Approach"]
        validate_lanes(lanes)
        return lanes, mapping
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Invalid lane configuration: {exc}")
        return None


def video_page() -> None:
    badge("ACTUAL VIDEO DETECTIONS · PRETRAINED YOLOv8", "video")
    section("02 / COMPUTER VISION", "Turn traffic video into observations", "Detect cars, motorcycles, buses, and trucks using pretrained YOLOv8n and ByteTrack. No custom training is required.")
    st.info("Video results contain observed occupancy and unique tracker IDs. Waiting time, queues, and intersection throughput are measured only by the separate simulation; they cannot be reliably inferred from an arbitrary camera clip.")
    upload = st.file_uploader("Upload a traffic video", type=["mp4", "avi", "mov", "mkv", "m4v"], key=f"traffic_upload_{st.session_state.get('upload_version', 0)}", help="Up to 300 MB. CPU analysis is slower than playback; begin with a short clip.")
    calibrated = lane_editor()
    config_cols = st.columns(3)
    confidence = config_cols[0].slider("Detection confidence", .1, .9, .35, .05)
    frame_limit = config_cols[1].number_input("Maximum frames to analyze", 30, 36000, 300, 30, help="Analysis uses consecutive source frames to preserve tracking. Increase for longer clips.")
    image_size = config_cols[2].selectbox("Inference image size", [320, 480, 640, 960], index=2)
    model_path = ROOT / "models" / "yolov8n.pt"
    if not model_path.exists():
        st.warning("The pretrained model is not installed yet. Download it once; demo simulation works without it.")
        if st.button("Download pretrained YOLOv8n weights"):
            try:
                with st.spinner("Downloading official pretrained weights…"):
                    download_model(model_path)
                st.success("YOLOv8n is ready.")
            except Exception as exc:
                st.error(f"Model download failed: {exc}. Run scripts/download_model.py with an internet connection.")
    video_path = None
    if upload:
        digest = hashlib.sha256(upload.getbuffer()).hexdigest()
        target_dir = ROOT / "data" / "uploads"
        target_dir.mkdir(parents=True, exist_ok=True)
        video_path = target_dir / f"{digest}{Path(upload.name).suffix.lower()}"
        if not video_path.exists():
            video_path.write_bytes(upload.getbuffer())
        try:
            info = inspect_video(video_path)
            frame = info.first_frame.copy()
            if calibrated:
                for i, lane in enumerate(calibrated[0]):
                    points = np.array([(int(x * frame.shape[1]), int(y * frame.shape[0])) for x, y in lane.polygon], dtype=np.int32)
                    cv2.polylines(frame, [points], True, (45, 212, 191), 2)
                    cv2.putText(frame, lane.name, tuple(points[0] + (8, 24)), cv2.FONT_HERSHEY_SIMPLEX, .65, (45, 212, 191), 2)
            st.image(frame, caption=f"Camera calibration preview · {info.width}×{info.height} · {info.fps:.2f} fps · {info.frame_count} source frames", width="stretch")
        except Exception as exc:
            st.error(f"The video could not be opened: {exc}")
            video_path = None
    if st.button("Analyze video", type="primary", disabled=not (video_path and calibrated and model_path.exists()), width="stretch"):
        progress = st.progress(0., text="Loading YOLOv8n and initializing fresh tracks…")
        try:
            def on_progress(*args, **kwargs):
                # The analyzer reports completed and total source frames.
                done, total = args[:2]
                progress.progress(min(1., done / max(total, 1)), text=f"Analyzing consecutive frames · {done} / {total}")
            result = analyze_video(video_path, calibrated[0], AnalysisConfig(model_path=str(model_path), confidence=confidence, max_frames=int(frame_limit), image_size=image_size), progress_callback=on_progress)
            st.session_state.video_result = result
            st.session_state.video_lane_mapping = calibrated[1]
            st.session_state.video_source = upload.name
            st.session_state.video_path = str(video_path)
            st.session_state.video_lanes = calibrated[0]
            st.session_state.video_parameters = {"source_filename": upload.name, "model": "pretrained YOLOv8n", "confidence": confidence, "inference_image_size": image_size, "maximum_frames": int(frame_limit), "lanes": [lane.to_dict() for lane in calibrated[0]], "lane_approach_mapping": calibrated[1]}
            progress.progress(1., text="Video analysis complete")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}. Verify the video codec, dependencies, and model file, then retry.")
    if "video_result" in st.session_state:
        result = st.session_state.video_result
        st.divider()
        st.markdown(f'**Completed analysis: {html.escape(st.session_state.video_source)}**')
        for warning in result.warnings:
            st.warning(warning)
        counts = result.unique_counts
        cols = st.columns(4)
        for col, kind in zip(cols, ("car", "motorcycle", "bus", "truck")):
            col.metric(kind.capitalize(), counts.get(kind, 0), help="Distinct ByteTrack IDs within the analyzed segment. Occlusion and track loss may split an ID.")
        st.caption(f"Analyzed {result.processed_frames} consecutive frames. Counts are unique tracks, not summed frame detections. No number here is fabricated from demo data.")
        a, b = st.columns([1.5, 1])
        with a:
            if result.annotated_frame is not None:
                st.image(result.annotated_frame, caption="Latest analyzed frame · bounding boxes, tracker IDs, and calibrated lanes", width="stretch")
        with b:
            st.markdown("**Per-lane observations**")
            st.dataframe(result.per_lane.style.format({"density": "{:.0%}", "average_occupancy": "{:.2f}"}), hide_index=True, width="stretch")
            st.caption("Density = currently observed vehicles / configured lane capacity. A vehicle is counted once in its first observed lane for cumulative totals; occupancy follows its current lane.")
        if not result.timeline.empty:
            st.markdown("**Observed video timeline**")
            chart_data = occupancy_timeline(result.timeline)
            numeric_cols = [c for c in chart_data if c != "time_s"]
            chosen = st.multiselect("Video chart series", numeric_cols, default=numeric_cols[:4])
            if chosen:
                line_chart(chart_data, "time_s", chosen, "Observed vehicles by camera lane")
            video_signal_replay(result)
        exports = st.columns(3)
        exports[0].download_button("Download lane results", result.per_lane.to_csv(index=False), "video_lane_results.csv", "text/csv", width="stretch")
        exports[1].download_button("Download video timeline", result.timeline.to_csv(index=False), "video_timeline.csv", "text/csv", width="stretch")
        metadata = {**result.summary(), "configuration": st.session_state.get("video_parameters", {})}
        exports[2].download_button("Download analysis metadata", json.dumps(metadata, indent=2, default=str), "video_analysis.json", "application/json", width="stretch")
        if st.button("Clear video results and uploaded file"):
            # Only the session's content-addressed uploaded video is removed.
            result_path = Path(st.session_state.video_path)
            if result_path.parent.resolve() == (ROOT / "data" / "uploads").resolve():
                result_path.unlink(missing_ok=True)
            for key in ("video_result", "video_lane_mapping", "video_source", "video_lanes", "video_path", "video_parameters"):
                st.session_state.pop(key, None)
            st.session_state.upload_version = st.session_state.get("upload_version", 0) + 1
            st.rerun()


def video_signal_replay(result) -> None:
    with st.expander("Adaptive signal recommendations from observed density", expanded=True):
        st.caption("Replay the observed occupancy through the same safe signal controller. These are academic signal recommendations for your lane-to-approach mapping; the video and physical traffic lights are unaffected.")
        sample_count = result.timeline.time_s.nunique()
        index = st.slider("Observed frame sample", 0, sample_count - 1, min(sample_count - 1, 30)) if sample_count > 1 else 0
        replay = replay_observed_signals(result.timeline, st.session_state.video_lanes, st.session_state.video_lane_mapping, st.session_state.sim_config.signal_config, index)
        replay["show_queues"] = False
        st.markdown(render_signal_cards(replay), unsafe_allow_html=True)
        st.caption(f'Observed timestamp: {replay["time"]:.2f} s · occupancy / total mapped lane capacity: ' + " / ".join(f"{d} {replay['demands'][d]:.0%}" for d in DIRECTIONS))


def comparison_page() -> None:
    badge("SIMULATED EXPERIMENT · IDENTICAL ARRIVAL SCHEDULE")
    section("03 / PERFORMANCE", "Fixed timing versus adaptive intelligence", "Both controllers receive exactly the same vehicle arrival times, classes, road capacity, and experiment duration. Only signal timing changes.")
    config = st.session_state.sim_config
    st.caption(f"Seed {config.seed} · {config.duration} seconds · arrivals per minute: " + " / ".join(f"{d} {config.arrival_rates[d]}" for d in DIRECTIONS))
    if st.button("Run fair comparison", type="primary", width="stretch"):
        with st.spinner("Running both controllers against the same seeded arrivals…"):
            st.session_state.comparison = run_comparison(config)
    if "comparison" not in st.session_state:
        st.info("Run the experiment to see waiting time, queue length, and vehicle throughput for both strategies.")
        return
    result = st.session_state.comparison
    summary = pd.DataFrame(result.as_rows())
    st.dataframe(summary.round(2), hide_index=True, width="stretch")
    fixed_metrics = result.fixed.snapshot()["metrics"]
    adaptive_metrics = result.adaptive.snapshot()["metrics"]
    a, b, c = st.columns(3)
    fixed_wait = fixed_metrics["average_wait"]
    improvement = (fixed_wait - adaptive_metrics["average_wait"]) / fixed_wait * 100 if fixed_wait else 0.
    a.metric("Adaptive average wait", f'{adaptive_metrics["average_wait"]:.1f} s', f"{improvement:+.1f}% wait reduction")
    b.metric("Adaptive final queue", sum(result.adaptive.snapshot()["queues"].values()), f'{sum(result.adaptive.snapshot()["queues"].values()) - sum(result.fixed.snapshot()["queues"].values()):+d} vs fixed', delta_color="inverse")
    c.metric("Adaptive throughput", adaptive_metrics["throughput"], f'{adaptive_metrics["throughput"] - fixed_metrics["throughput"]:+d} vs fixed')
    st.caption("Results are measured outcomes of this run. Adaptive control can perform worse for some arrival patterns; no improvement is guaranteed.")
    frames = {"Fixed-time": pd.DataFrame(result.fixed.history), "Adaptive": pd.DataFrame(result.adaptive.history)}
    for metric, title, unit in [("average_wait", "Average accumulated waiting time", "Seconds / arrived vehicle"), ("total_queue", "Queued vehicles over time", "Vehicles"), ("throughput", "Cumulative vehicle throughput", "Exited vehicles")]:
        fig = go.Figure()
        for (strategy, frame), color in zip(frames.items(), ("#94a3b8", "#2dd4bf")):
            if metric in frame:
                fig.add_trace(go.Scatter(x=frame["time"], y=frame[metric], name=strategy, line=dict(color=color, width=2.5)))
        fig.update_layout(**chart_layout(title), xaxis_title="Simulation time (s)", yaxis_title=unit)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown("**Metric definitions**")
    st.caption("Average wait includes accumulated stopped time for every arrived vehicle, including unfinished vehicles. Average queue is the time integral of all queued vehicles divided by experiment duration. Throughput counts exited vehicles. Vehicles still approaching, queued, or crossing at the horizon remain unfinished. The finite horizon is identical for both strategies.")
    combined = pd.concat([frame.assign(strategy=strategy) for strategy, frame in frames.items()], ignore_index=True)
    x, y = st.columns(2)
    x.download_button("Download comparison summary", summary.to_csv(index=False), "comparison_summary.csv", "text/csv", width="stretch")
    y.download_button("Download complete experiment history", combined.to_csv(index=False), "comparison_history.csv", "text/csv", width="stretch")


def guide_page() -> None:
    badge("ACADEMIC PROTOTYPE · ENGLISH PRESENTATION")
    section("04 / PROJECT NOTES", "AI-Powered Smart Traffic Management System for Iraq", "An explainable university application combining pretrained vehicle detection with safe adaptive signal simulation.")
    st.markdown("""
**Presentation flow**

1. Open **Live intersection**, start the demo, and explain density, phase timers, and queue response.
2. Switch between adaptive, fixed, and manual modes. A manual phase request follows the same clearance rules.
3. Open **Controller comparison** and run the paired experiment with the same arrival schedule.
4. Open **Video intelligence**, upload a clip, calibrate lane regions and compass mappings, then analyze it.
5. Replay observed lane density through the controller and export the detection results and experiment CSV files.

**How the AI is used**

Pretrained YOLOv8n identifies COCO vehicle classes: car, motorcycle, bus, and truck. ByteTrack associates detections across consecutive frames. Persistent track-ID sets prevent repeatedly counting the same track. Adaptive signal decisions use a transparent demand-based control policy; they are not a trained reinforcement learning model. No custom training or Iraqi traffic dataset is required.

**What the numbers mean**

- **Video:** actual model detections, instantaneous lane occupancy, occupancy-to-capacity density, and cumulative unique tracker IDs. Track loss, occlusion, perspective, and domain differences can affect accuracy. A vehicle leaving and returning may receive another ID.
- **Demo and comparison:** synthetic arrivals and modeled vehicle movement, queues, stopped waiting time, and exits. City names label illustrative scenarios, not measured conditions in those cities.
- **Safety:** North/South and East/West run as compatible through-movement phases. Green is bounded, transitions include yellow and all-red, and opposing demand receives service. Turning traffic, pedestrians, emergency priority, network coordination, and physical hardware are outside this model.

**Technology**

Python · pretrained YOLOv8 · ByteTrack · OpenCV · Pandas · Streamlit · Plotly. See README.md for architecture, Windows startup, metric formulas, tests, and source references.
""")
    with st.expander("Active signal parameters"):
        from dataclasses import asdict
        st.json(asdict(st.session_state.sim_config))


{"Live intersection": live_page, "Video intelligence": video_page, "Controller comparison": comparison_page, "Project guide": guide_page}[page]()
st.markdown('<div class="app-footer">IRAQ SMART TRAFFIC / AI APPLICATION LAB <span>Simulation & academic prototype · No physical traffic control</span></div>', unsafe_allow_html=True)
