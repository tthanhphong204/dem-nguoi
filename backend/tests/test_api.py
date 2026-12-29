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


def test_root_redirects_to_frontend(client):
    response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == main.FRONTEND_URL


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
    assert result["count"] == 1
    assert result["detections"] == [expected_detection]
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


def test_confirmed_face_keeps_person_detection():
    person = {"class_name": "person", "box": [20, 20, 100, 160], "conf": 0.9}
    face = {"box": [40, 30, 70, 65]}

    detections, faces = main.prioritize_faces([person], [face])

    assert detections == [person]
    assert faces == [face]


def test_single_haar_face_candidate_is_not_discarded(monkeypatch):
    class OneFaceCascade:
        def detectMultiScale(self, *args, **kwargs):
            return np.array([[10, 10, 50, 50]])

    class NoEyeCascade:
        def empty(self):
            return True

    monkeypatch.setattr(main, "face_cascades", [OneFaceCascade()])
    monkeypatch.setattr(main, "glasses_cascade", NoEyeCascade())

    assert len(main.detect_faces(np.zeros((100, 100, 3), dtype=np.uint8))) == 1


def test_confidence_slider_threshold_applies_to_people(monkeypatch):
    class OneDetectionSession:
        def get_inputs(self):
            return [type("Input", (), {"name": "images"})()]

        def run(self, outputs, inputs):
            predictions = np.zeros((1, 84, 1), dtype=np.float32)
            predictions[0, :4, 0] = [320, 320, 100, 100]
            predictions[0, 4, 0] = 0.4
            return [predictions]

    monkeypatch.setattr(main, "session", OneDetectionSession())
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    assert len(main.detect(image, 0.3)) == 1
    assert main.detect(image, 0.5) == []


def test_detect_video_samples_inference_and_returns_browser_compatible_mp4(client, monkeypatch):
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(60)]

    class FakeCapture:
        def __init__(self, path):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return {
                cv2.CAP_PROP_FPS: 30,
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

    def fake_ffmpeg(command, **kwargs):
        assert command[command.index("-map") + 1] == "1:v:0"
        assert command[command.index("-map", command.index("-map") + 1) + 1] == "0:a?"
        assert command[command.index("-c:v") + 1] == "libx264"
        Path(command[-1]).write_bytes(b"fake-mp4")

    monkeypatch.setattr(main.subprocess, "run", fake_ffmpeg)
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
    assert result["frames_processed"] == 60
    assert result["inference_frames"] == 4
    assert result["inference_fps"] == 2
    assert result["face_count"] == 4
    assert result["counts"] == [{"class_name": "person", "count": 4}]
    assert base64.b64decode(result["annotated_video_base64"]) == b"fake-mp4"
