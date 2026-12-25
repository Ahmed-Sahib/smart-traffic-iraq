"""Deterministic video accounting tests; no internet or pretrained weights needed."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from traffic_ai.detection import AnalysisConfig, Observation, TrackCounter, _observations, analyze_video, inspect_video
from traffic_ai.lanes import Lane, congestion_level, default_lanes, lane_for_point, point_in_polygon, validate_lanes


class LaneTests(unittest.TestCase):
    def test_roundtrip_and_boundary(self):
        lane = Lane("Near", ((0, 0), (.5, 0), (.5, 1), (0, 1)), 4)
        self.assertEqual(Lane.from_dict(lane.to_dict()), lane)
        self.assertTrue(point_in_polygon((.5, .5), lane.polygon))
        self.assertFalse(point_in_polygon((.8, .5), lane.polygon))

    def test_invalid_regions(self):
        for polygon in (((0, 0), (.5, .5), (1, 1)), ((0, 0), (1, 1), (0, 1), (1, 0)), ((0, 0), (2, 0), (1, 1))):
            with self.assertRaises(ValueError):
                Lane("Bad", polygon)
        with self.assertRaises(ValueError):
            validate_lanes([Lane("Repeated", ((0, 0), (1, 0), (1, 1))), Lane("repeated", ((0, 0), (1, 0), (1, 1)))])

    def test_shared_boundaries_are_assigned_once(self):
        lanes = default_lanes()
        self.assertEqual(lane_for_point((.25, .6), lanes).name, "Lane 1")
        self.assertEqual([congestion_level(x) for x in (0, .35, .7, 1.4)], ["Low", "Moderate", "High", "High"])


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.lanes = [Lane("Left", ((0, 0), (.5, 0), (.5, 1), (0, 1)), 2),
                      Lane("Right", ((.5, 0), (1, 0), (1, 1), (.5, 1)), 2)]

    def test_same_id_counted_once_across_time_class_change_and_lane_change(self):
        counter = TrackCounter(self.lanes)
        left = Observation(7, "car", (10, 10, 30, 50))
        right = Observation(7, "truck", (70, 10, 90, 50))
        counter.update([left, left], 100, 100)
        counter.update([], 100, 100)  # temporary occlusion
        occupancy = counter.update([right], 100, 100)
        self.assertEqual(sum(counter.unique_counts.values()), 1)
        self.assertEqual(counter.unique_counts["car"], 1)
        self.assertEqual(counter.lane_unique["Left"], 1)
        self.assertEqual(counter.lane_unique["Right"], 0)
        self.assertEqual(occupancy["Right"], 1)
        self.assertEqual(counter.lane_table().set_index("lane").loc["Right", "density"], .5)

    def test_untracked_detections_affect_occupancy_only(self):
        counter = TrackCounter(self.lanes)
        counter.update([Observation(None, "bus", (10, 10, 30, 50))], 100, 100)
        self.assertEqual(counter.last_occupancy["Left"], 1)
        self.assertEqual(sum(counter.unique_counts.values()), 0)
        self.assertEqual(counter.untracked_detections, 1)

    def test_later_lane_entry_is_counted_once(self):
        counter = TrackCounter(self.lanes)
        counter.update([Observation(1, "motorcycle", (10, 110, 30, 120))], 100, 100)
        counter.update([Observation(1, "motorcycle", (10, 10, 30, 20))], 100, 100)
        counter.update([Observation(1, "motorcycle", (10, 10, 30, 20))], 100, 100)
        self.assertEqual(counter.lane_unique["Left"], 1)
        self.assertEqual(counter.unique_counts["motorcycle"], 1)


class _Array:
    def __init__(self, value):
        self.value = np.array(value)
    def cpu(self):
        return self
    def numpy(self):
        return self.value


class _Boxes:
    xyxy = _Array([[10, 10, 25, 30]])
    cls = _Array([2])
    id = _Array([123])
    def __len__(self):
        return 1


class _FakeModel:
    def __init__(self, *args, **kwargs):
        pass
    def track(self, source, **kwargs):
        return [SimpleNamespace(boxes=_Boxes(), plot=lambda: source.copy())]


class VideoPipelineTests(unittest.TestCase):
    def test_all_required_coco_classes_are_mapped_and_people_excluded(self):
        class MappedBoxes(SimpleNamespace):
            def __len__(self):
                return 5
        boxes = MappedBoxes(xyxy=_Array([[0, 0, 1, 1]] * 5), cls=_Array([2, 3, 5, 7, 0]), id=_Array([11, 12, 13, 14, 15]))
        observed = _observations(SimpleNamespace(boxes=boxes))
        self.assertEqual([x.class_name for x in observed], ["car", "motorcycle", "bus", "truck"])
        counter = TrackCounter([Lane("All", ((0, 0), (1, 0), (1, 1), (0, 1)))])
        counter.update(observed, 10, 10)
        counter.update(observed, 10, 10)
        self.assertEqual(dict(counter.unique_counts), {"car": 1, "motorcycle": 1, "bus": 1, "truck": 1})

    def test_real_decode_and_mocked_tracking_pipeline(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / "test.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            self.assertTrue(writer.isOpened())
            for _ in range(8):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()
            info = inspect_video(video)
            self.assertEqual((info.width, info.height, info.frame_count), (64, 48, 8))
            model_path = Path(directory) / "yolov8n.pt"
            model_path.write_bytes(b"mock-only")
            updates = []
            lanes = [Lane("Camera lane", ((0, 0), (1, 0), (1, 1), (0, 1)), 5)]
            with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=_FakeModel)}):
                result = analyze_video(video, lanes, AnalysisConfig(model_path=model_path, max_frames=5, sample_every=2),
                                       progress_callback=lambda n, total, frame: updates.append((n, total, frame.shape)))
            self.assertEqual(result.processed_frames, 5)
            self.assertEqual(result.unique_counts["car"], 1)
            self.assertEqual(result.unique_total, 1)
            self.assertEqual(result.duration, .5)
            self.assertEqual(result.per_lane.iloc[0]["occupancy"], 1)
            self.assertEqual(updates[-1][:2], (5, 5))
            self.assertTrue(any("Partial video" in warning for warning in result.warnings))
            self.assertEqual(result.annotated_frame.shape, (48, 64, 3))

    def test_bad_video_is_actionable(self):
        with self.assertRaisesRegex(ValueError, "cannot be decoded"):
            inspect_video("does-not-exist.mp4")


if __name__ == "__main__":
    unittest.main()
