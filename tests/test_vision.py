import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.app import CameraRunner
from src.contracts import Observation
from src.pipeline import Pipeline
from src.vision.capture import VideoSource
from src.vision.floor import FloorPlane
from src.vision.identity import IdentityManager, Topology
from src.vision.privacy import PrivatePreview

ROOT = Path(__file__).resolve().parents[1]


def test_handoff_and_ambiguity():
    topology = Topology([{"from": "A", "to": "B", "min_s": 1, "max_s": 5}])
    manager = IdentityManager(topology)
    red, blue = np.eye(2, dtype=float)
    assert manager.update("A", 0, [1, 2], {1: red, 2: blue}) == {1: None, 2: None}
    origin = manager.update("A", 0.1, [1, 2], {1: red, 2: blue})
    assert manager.update("A", 0.5, [], {}) == {}
    manager.update("B", 2, [1, 2, 3], {1: blue, 2: red})
    assert manager.update("B", 2.1, [1, 2, 3], {1: blue, 2: red}) == {1: origin[2], 2: origin[1], 3: None}
    manager.update("C", 3.9, [1], {1: red})
    assert manager.update("C", 4, [1], {1: red})[1] not in origin.values()
    other = IdentityManager(topology, min_samples=1)
    other.update("A", 0, [1, 2], {1: red, 2: red})
    assert other.update("B", 2, [1], {1: red}) == {1: None}
    assert not topology.allows("A", "B", 0.9)
    assert not topology.allows("A", "B", 5.1)
    assert not topology.allows("B", "A", 3)
    with pytest.raises(ValueError):
        Topology([{"from": "A", "to": "B", "min_s": -1, "max_s": 3}])


def test_floor_measured_scene():
    plane = FloorPlane.load(ROOT / "eval/vision/pitch-floor.json")
    assert len(plane.errors) == 6 and max(plane.errors) < 0.30
    assert plane.project((635, 90), (1280, 720)) == pytest.approx(plane.project((317.5, 45), (640, 360)))
    assert plane.project((25, 50), (1280, 720)) is None
    assert plane.project((317, 45), (640, 300)) is None


def test_shared_floor_separates_similar_clothing():
    manager = IdentityManager(min_samples=1)
    same = np.array([1.0, 0.0])
    source = manager.update("A", 0, [1, 2], {1: same, 2: same}, {1: [1.0, 0.0], 2: [9.0, 0.0]})
    manager.update("A", 0.1, [], {})
    target = manager.update("B", 1, [5, 6], {5: same, 6: same}, {5: [8.8, 0.2], 6: [1.1, 0.2]})
    assert target == {5: source[2], 6: source[1]}


def test_preview_drops_facial_detail_on_missed_detection():
    # Два разных высокочастотных изображения с одинаковым средним в каждой ячейке.
    checks = np.indices((200, 320)).sum(axis=0) % 2 * 255
    a = np.repeat(checks[:, :, None], 3, axis=-1).astype(np.uint8)
    preview = PrivatePreview()
    assert not preview.detector.empty()
    assert np.array_equal(preview.render(a), preview.render(255 - a))
    runner = CameraRunner("cam", Pipeline(), "unused")
    obs = Observation(camera_id="cam", t=0, frame_id=1, width=320, height=200)
    runner._publish_frame(a, obs)
    jpg = cv2.imdecode(np.frombuffer(runner.jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert jpg.std() < 1


def test_disconnected_camera_leaves_second_camera_running(tmp_path, monkeypatch):
    from src.vision import pose

    image = np.zeros((96, 128, 3), np.uint8)
    path = str(tmp_path / "source.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (128, 96))
    assert writer.isOpened()
    for _ in range(45):
        writer.write(image)
    writer.release()
    monkeypatch.setattr(pose, "YoloPoseTracker", lambda *a, **k: lambda frame, t: [])
    pipeline = Pipeline()
    cam_a, cam_b = [CameraRunner(cam, pipeline, path).start() for cam in ("A", "B")]

    def wait_for(predicate):
        deadline = time.monotonic() + 5
        while not predicate():
            assert time.monotonic() < deadline
            threading.Event().wait(0.02)

    try:
        wait_for(lambda: cam_a.jpeg and cam_b.jpeg)
        cam_a.stop()
        fid = pipeline.last_obs["B"].frame_id
        wait_for(lambda: pipeline.last_obs["B"].frame_id > fid)
        assert cam_a.jpeg is None and cam_b.connected
    finally:
        cam_a.stop()
        cam_b.stop()


def test_capture_recovers_after_open_failure(monkeypatch):
    class Capture:
        def __init__(self, fail):
            self.fail = fail

        def isOpened(self):
            return not self.fail

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            pass

    source = VideoSource("http://test.invalid/video", reconnect_delay=0.01)
    attempts = []
    def open_capture():
        attempts.append(1)
        return Capture(len(attempts) == 1)
    monkeypatch.setattr(source, "_open", open_capture)
    source.start()
    try:
        deadline = time.monotonic() + 3
        while source.latest()[2] == 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert source.connected and len(attempts) == 2
    finally:
        source.stop()
