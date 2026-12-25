"""Pretrained YOLOv8 video observations with persistent ByteTrack identities.

No training, simulated waiting times, or inferred physical road density is used.
Density is an explicitly configured occupancy / capacity proxy for a camera ROI.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable
import os
import urllib.request

import cv2
import numpy as np
import pandas as pd

from traffic_ai.lanes import Lane, congestion_level, lane_for_point, validate_lanes


CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "yolov8n.pt"


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    first_frame: np.ndarray = field(repr=False)
    fps_is_fallback: bool = False


def inspect_video(video_path: str | Path) -> VideoInfo:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError("The uploaded video cannot be decoded. Try a valid MP4 (H.264), AVI, or MOV video.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError("The video contains no readable frames.")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fallback = not np.isfinite(source_fps) or source_fps <= 0 or source_fps > 1000
        fps = 25.0 if fallback else source_fps
        count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        return VideoInfo(frame.shape[1], frame.shape[0], fps, count, count / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), fallback)
    finally:
        capture.release()


@dataclass
class AnalysisConfig:
    model_path: str | Path = DEFAULT_MODEL
    confidence: float = .35
    max_frames: int | None = 900
    image_size: int = 640
    sample_every: int = 5
    save_annotated_video: bool = False
    output_path: str | Path | None = None

    def __post_init__(self) -> None:
        if not .05 <= self.confidence <= .95:
            raise ValueError("Confidence must be between 0.05 and 0.95.")
        if self.max_frames is not None and (isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int) or self.max_frames < 1):
            raise ValueError("Frame limit must be positive or None for the full video.")
        if not isinstance(self.image_size, int) or not isinstance(self.sample_every, int) or self.image_size < 160 or self.sample_every < 1:
            raise ValueError("Image size must be at least 160 and sampling interval must be positive.")


@dataclass(frozen=True)
class Observation:
    track_id: int | None
    class_name: str
    box: tuple[float, float, float, float]


class TrackCounter:
    """Count a track once globally and once in its first observed lane.

    A moving track may occupy another ROI later; this updates occupancy without
    inflating cumulative lane counts. Tracking fragmentation can still overcount
    a physical vehicle after a long occlusion, and is disclosed in the UI.
    """

    def __init__(self, lanes: Iterable[Lane]):
        self.lanes = validate_lanes(lanes)
        self.unique_counts = Counter({name: 0 for name in CLASS_NAMES.values()})
        self.track_classes: dict[int, str] = {}
        self.track_lanes: dict[int, str] = {}
        self.lane_unique = Counter({lane.name: 0 for lane in self.lanes})
        self.peak = Counter({lane.name: 0 for lane in self.lanes})
        self.occupancy_sum = Counter({lane.name: 0 for lane in self.lanes})
        self.frames = 0
        self.last_occupancy = Counter({lane.name: 0 for lane in self.lanes})
        self.untracked_detections = 0

    def update(self, observations: list[Observation], width: int, height: int) -> Counter:
        occupancy = Counter({lane.name: 0 for lane in self.lanes})
        seen_this_frame: set[int] = set()
        for obs in observations:
            if obs.class_name not in CLASS_NAMES.values():
                continue
            if obs.track_id is not None and obs.track_id in seen_this_frame:
                continue
            if obs.track_id is not None:
                seen_this_frame.add(obs.track_id)
            x1, _, x2, y2 = obs.box
            lane = lane_for_point(((x1 + x2) / (2 * width), y2 / height), self.lanes)
            if lane:
                occupancy[lane.name] += 1
            if obs.track_id is None:
                self.untracked_detections += 1
                continue
            if obs.track_id not in self.track_classes:
                self.track_classes[obs.track_id] = obs.class_name
                self.unique_counts[obs.class_name] += 1
            if lane and obs.track_id not in self.track_lanes:
                self.track_lanes[obs.track_id] = lane.name
                self.lane_unique[lane.name] += 1
        self.frames += 1
        for lane in self.lanes:
            self.peak[lane.name] = max(self.peak[lane.name], occupancy[lane.name])
            self.occupancy_sum[lane.name] += occupancy[lane.name]
        self.last_occupancy = occupancy
        return occupancy

    def lane_table(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "lane": lane.name,
            "occupancy": self.last_occupancy[lane.name],
            "capacity": lane.capacity,
            "density": self.last_occupancy[lane.name] / lane.capacity,
            "congestion": congestion_level(self.last_occupancy[lane.name] / lane.capacity),
            "unique_vehicles": self.lane_unique[lane.name],
            "peak_occupancy": self.peak[lane.name],
            "average_occupancy": self.occupancy_sum[lane.name] / max(1, self.frames),
        } for lane in self.lanes])


@dataclass
class AnalysisResult:
    info: VideoInfo
    processed_frames: int
    unique_counts: dict[str, int]
    per_lane: pd.DataFrame
    timeline: pd.DataFrame
    annotated_frame: np.ndarray = field(repr=False)
    warnings: list[str] = field(default_factory=list)
    output_video_path: str | None = None
    cancelled: bool = False

    @property
    def source_frames(self) -> int:
        return self.info.frame_count

    @property
    def fps(self) -> float:
        return self.info.fps

    @property
    def duration(self) -> float:
        return self.processed_frames / self.info.fps

    @property
    def unique_total(self) -> int:
        return sum(self.unique_counts.values())

    def summary(self) -> dict:
        return {"data_source": "Actual uploaded video — pretrained YOLOv8 + ByteTrack observations", "unique_tracks": self.unique_total,
                "class_counts": self.unique_counts, "processed_frames": self.processed_frames,
                "source_frames": self.source_frames, "analyzed_seconds": round(self.duration, 3),
                "density_definition": "Current vehicles in ROI / configured ROI vehicle capacity; not physical vehicles/km",
                "count_definition": "Distinct tracker IDs within this analysis run; IDs can fragment after occlusions",
                "cancelled": self.cancelled, "warnings": self.warnings}


def download_model(path: str | Path = DEFAULT_MODEL) -> Path:
    """Fetch only the official pretrained YOLOv8 nano checkpoint, atomically."""
    target = Path(path).resolve()
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "SmartTrafficAcademicPrototype/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        if temporary.stat().st_size < 1_000_000:
            raise RuntimeError("The checkpoint download is incomplete.")
        temporary.replace(target)
        return target
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download pretrained YOLOv8 weights. Check the internet connection or place the official yolov8n.pt in {target.parent}. Details: {exc}") from exc


def annotate_frame(frame: np.ndarray, lanes: list[Lane], occupancy: Counter | dict | None = None) -> np.ndarray:
    """Add normalized camera regions to a BGR frame and return an RGB image."""
    annotated = frame.copy()
    height, width = frame.shape[:2]
    colors = [(246, 190, 43), (94, 210, 80), (235, 138, 220), (40, 205, 250)]
    for i, lane in enumerate(lanes):
        points = np.array([(int(x * (width - 1)), int(y * (height - 1))) for x, y in lane.polygon], dtype=np.int32)
        color = colors[i % len(colors)]
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [points], color)
        annotated = cv2.addWeighted(overlay, .09, annotated, .91, 0)
        cv2.polylines(annotated, [points], True, color, max(1, width // 500))
        x, y = points[0]
        label = f"{lane.name}: {occupancy.get(lane.name, 0)} / {lane.capacity}" if occupancy is not None else lane.name
        cv2.putText(annotated, label, (max(0, min(int(x), width - 150)), max(22, int(y) + 22)), cv2.FONT_HERSHEY_SIMPLEX, max(.4, width / 1800), color, 2, cv2.LINE_AA)
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)


def _observations(result) -> list[Observation]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    coordinates = boxes.xyxy.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    ids = boxes.id.cpu().numpy().astype(int).tolist() if boxes.id is not None else [None] * len(coordinates)
    return [Observation(track_id, CLASS_NAMES[int(class_id)], tuple(float(v) for v in box))
            for box, class_id, track_id in zip(coordinates, classes, ids) if int(class_id) in CLASS_NAMES]


def analyze_video(video_path: str | Path, lanes: Iterable[Lane], config: AnalysisConfig | None = None,
                  progress_callback: Callable[[int, int, np.ndarray], None] | None = None,
                  cancel_callback: Callable[[], bool] | None = None) -> AnalysisResult:
    config = config or AnalysisConfig()
    lanes = validate_lanes(lanes)
    info = inspect_video(video_path)
    model_path = Path(config.model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Pretrained model missing: {model_path}. Use Download pretrained model first.")
    # Keep Ultralytics settings writable and inside this project on Windows.
    settings_path = PROJECT_ROOT / ".cache" / "ultralytics"
    settings_path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(settings_path))
    from ultralytics import YOLO
    model = YOLO(str(model_path), task="detect")  # New tracker for each run; no stale IDs.
    capture = cv2.VideoCapture(str(video_path))
    writer = None
    counter = TrackCounter(lanes)
    timeline = []
    processed = 0
    last_total_vehicles = 0
    warnings = []
    annotated = info.first_frame
    output_path = None
    cancelled = False
    if info.fps_is_fallback:
        warnings.append("Video FPS was missing or invalid; timestamps use an explicitly assumed 25 FPS.")
    expected = min(info.frame_count, config.max_frames) if info.frame_count and config.max_frames else (config.max_frames or info.frame_count)
    try:
        if config.save_annotated_video:
            destination = Path(config.output_path or (PROJECT_ROOT / "data" / "outputs" / "annotated_video.mp4"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (info.width, info.height))
            if not writer.isOpened():
                raise RuntimeError("OpenCV cannot create the annotated MP4. Disable annotated video export and try again.")
            output_path = str(destination)
        while config.max_frames is None or processed < config.max_frames:
            if cancel_callback and cancel_callback():
                cancelled = True
                warnings.append("Analysis was cancelled; all displayed results cover only processed frames.")
                break
            ok, frame = capture.read()
            if not ok:
                break
            results = model.track(source=frame, persist=True, tracker="bytetrack.yaml", classes=list(CLASS_NAMES),
                                  conf=config.confidence, imgsz=config.image_size, verbose=False, device="cpu")
            observations = _observations(results[0])
            last_total_vehicles = len(observations)
            occupancy = counter.update(observations, info.width, info.height)
            # Ultralytics plot includes class, confidence and track ID labels.
            annotated = annotate_frame(results[0].plot(), lanes, occupancy)
            processed += 1
            if writer:
                writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
            if processed == 1 or processed % config.sample_every == 0 or (expected and processed == expected):
                for lane in lanes:
                    density = occupancy[lane.name] / lane.capacity
                    timeline.append({"time_s": (processed - 1) / info.fps, "frame": processed,
                                     "lane": lane.name, "vehicles": occupancy[lane.name], "density": density,
                                     "congestion": congestion_level(density), "unique_count": counter.lane_unique[lane.name],
                                     "total_vehicles": len(observations), "unique_total": len(counter.track_classes)})
                if progress_callback:
                    progress_callback(processed, expected or processed, annotated)
        if processed == 0:
            raise ValueError("No frames were analyzed. The video may be unreadable or analysis was cancelled before it began.")
        if not timeline or timeline[-1]["frame"] != processed:
            for lane in lanes:
                density = counter.last_occupancy[lane.name] / lane.capacity
                timeline.append({"time_s": (processed - 1) / info.fps, "frame": processed,
                                 "lane": lane.name, "vehicles": counter.last_occupancy[lane.name], "density": density,
                                 "congestion": congestion_level(density), "unique_count": counter.lane_unique[lane.name],
                                 "total_vehicles": last_total_vehicles, "unique_total": len(counter.track_classes)})
            if progress_callback:
                progress_callback(processed, expected or processed, annotated)
        if info.frame_count and processed < info.frame_count:
            warnings.append(f"Partial video: analyzed {processed:,} of {info.frame_count:,} source frames. Counts cover only this interval.")
        warnings.append("Unique counts represent tracker IDs. Long occlusions, camera cuts, or ID changes can count a physical vehicle more than once; no perfect re-identification is claimed.")
        if counter.untracked_detections:
            warnings.append(f"{counter.untracked_detections:,} frame-level detections had no confirmed tracker ID; they affect occupancy but are excluded from unique counts.")
        if output_path:
            warnings.append("Annotated MP4 uses the local OpenCV MPEG-4 codec; download it for playback if your browser does not support this codec.")
        return AnalysisResult(info, processed, dict(counter.unique_counts), counter.lane_table(), pd.DataFrame(timeline),
                              annotated, warnings, output_path, cancelled)
    finally:
        capture.release()
        if writer:
            writer.release()
