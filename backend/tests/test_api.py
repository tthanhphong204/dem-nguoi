import base64
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeSession:
    def __init__(self, *args, **kwargs):
        pass


with patch.object(onnxruntime, "InferenceSession", FakeSession):
    main = importlib.import_module("main")


@pytest.fixture
def client():
    with TestClient(main.app) as test_client:
        yield test_client


def png_bytes():
    success, encoded = cv2.imencode(".png", np.zeros((48, 64, 3), dtype=np.uint8))
    assert success
    return encoded.tobytes()


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_detect_image_returns_detections_and_annotated_png(client, monkeypatch):
    expected_detection = {
        "box": [1, 2, 20, 30],
        "class_id": 0,
        "class_name": "person",
        "conf": 0.91,
    }

    def fake_detect(image, confidence_threshold):
        assert confidence_threshold == pytest.approx(0.6)
        return [expected_detection]

    monkeypatch.setattr(main, "detect", fake_detect)
    monkeypatch.setattr(main, "detect_faces", lambda image: [{"box": [2, 3, 10, 12]}])
    response = client.post(
        "/api/detect/image",
        files={"file": ("sample.png", png_bytes(), "image/png")},
        data={"confidence_threshold": "0.6"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["count"] == 0
    assert result["detections"] == []
    assert result["face_count"] == 1
    assert result["annotated_image_mime"] == "image/png"
    decoded = cv2.imdecode(
        np.frombuffer(
            base64.b64decode(result["annotated_image_base64"]),
            dtype=np.uint8,
        ),
        cv2.IMREAD_COLOR,
    )
    assert decoded.shape == (48, 64, 3)


def test_rejects_unsupported_file_type(client):
    response = client.post(
        "/api/detect/image",
        files={"file": ("sample.gif", b"not an image", "image/gif")},
    )

    assert response.status_code == 415
    assert "JPG" in response.json()["detail"]


def test_rejects_oversized_image(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_IMAGE", 8)
    response = client.post(
        "/api/detect/image",
        files={"file": ("sample.png", b"0123456789", "image/png")},
    )

    assert response.status_code == 413


def test_face_is_kept_only_inside_a_person_box():
    people = [{"class_name": "person", "box": [20, 20, 100, 160]}]
    faces = [{"box": [40, 30, 70, 65]}]

    assert main.filter_faces_inside_people(people, faces) == faces

    assert main.filter_faces_inside_people(
        [{"class_name": "chair", "box": [20, 20, 100, 160]}],
        faces,
    ) == faces


def test_confirmed_face_replaces_person_label():
    person = {"class_name": "person", "box": [20, 20, 100, 160], "conf": 0.9}
    face = {"box": [40, 30, 70, 65]}

    detections, faces = main.prioritize_faces([person], [face])

    assert detections == []
    assert faces == [face]


def test_detect_video_processes_every_frame_and_returns_annotated_mp4(client, monkeypatch):
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(3)]

    class FakeCapture:
        def __init__(self, path):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return {
                cv2.CAP_PROP_FPS: 1,
                cv2.CAP_PROP_FRAME_WIDTH: 64,
                cv2.CAP_PROP_FRAME_HEIGHT: 48,
                cv2.CAP_PROP_FRAME_COUNT: len(frames),
            }[prop]

        def read(self):
            if self.index == len(frames):
                return False, None
            frame = frames[self.index]
            self.index += 1
            return True, frame

        def release(self):
            pass

    class FakeWriter:
        def __init__(self, path, *args):
            self.path = path
            self.frames_written = 0

        def isOpened(self):
            return True

        def write(self, frame):
            self.frames_written += 1

        def release(self):
            Path(self.path).write_bytes(b"fake-mp4")

    monkeypatch.setattr(main.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(main.cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(main.cv2, "VideoWriter_fourcc", lambda *args: 0)
    monkeypatch.setattr(
        main,
        "detect",
        lambda image, threshold: [{
            "box": [1, 2, 20, 30],
            "class_id": 0,
            "class_name": "person",
            "conf": 0.9,
        }],
    )
    monkeypatch.setattr(main, "detect_faces", lambda image: [{"box": [2, 3, 10, 12]}])

    response = client.post(
        "/api/detect/video",
        files={"file": ("sample.mp4", b"input-video", "video/mp4")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["frames_processed"] == 3
    assert result["face_count"] == 3
    assert result["counts"] == []
    assert base64.b64decode(result["annotated_video_base64"]) == b"fake-mp4"
