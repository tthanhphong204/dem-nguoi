import base64
import math
import os
import subprocess
import tempfile
import time
from collections import Counter

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

MODEL_PATH = os.getenv("MODEL_PATH", "yolo11n.onnx")
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173").rstrip("/")
MAX_IMAGE_MB = int(os.getenv("MAX_IMAGE_MB", "8"))
MAX_VIDEO_MB = int(os.getenv("MAX_VIDEO_MB", "20"))
MAX_VIDEO_RESULT_MB = int(os.getenv("MAX_VIDEO_RESULT_MB", "30"))
MAX_VIDEO_SECONDS = int(os.getenv("MAX_VIDEO_SECONDS", "10"))
MAX_VIDEO_FPS = int(os.getenv("MAX_VIDEO_FPS", "30"))
VIDEO_INFERENCE_FPS = float(os.getenv("VIDEO_INFERENCE_FPS", "2"))
MAX_VIDEO_DIMENSION = int(os.getenv("MAX_VIDEO_DIMENSION", "1920"))
MAX_IMAGE = MAX_IMAGE_MB * 1024 * 1024
MAX_VIDEO = MAX_VIDEO_MB * 1024 * 1024
MAX_VIDEO_RESULT = MAX_VIDEO_RESULT_MB * 1024 * 1024
MAX_VIDEO_FRAMES = MAX_VIDEO_SECONDS * MAX_VIDEO_FPS
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
IOU_THRESHOLD = 0.45
if min(
    MAX_IMAGE_MB,
    MAX_VIDEO_MB,
    MAX_VIDEO_RESULT_MB,
    MAX_VIDEO_SECONDS,
    MAX_VIDEO_FPS,
    MAX_VIDEO_DIMENSION,
) <= 0:
    raise RuntimeError("Cac gioi han upload/video phai lon hon 0")
if not math.isfinite(CONFIDENCE_THRESHOLD) or not 0 <= CONFIDENCE_THRESHOLD <= 1:
    raise RuntimeError("CONFIDENCE_THRESHOLD phai nam trong khoang 0..1")
if not math.isfinite(VIDEO_INFERENCE_FPS) or VIDEO_INFERENCE_FPS <= 0:
    raise RuntimeError("VIDEO_INFERENCE_FPS phai lon hon 0")
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)

app = FastAPI(title="YOLO Object Detection API")
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://localhost:8080",
    ).split(",")
    if origin.strip()
]
if not allowed_origins:
    raise RuntimeError("Can cau hinh it nhat mot origin trong ALLOWED_ORIGINS")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
SIZE = 640
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])
face_cascade_names = (
    "haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_frontalface_alt.xml",
    "haarcascade_frontalface_alt_tree.xml",
    "haarcascade_profileface.xml",
)
face_cascades = []
for cascade_name in face_cascade_names:
    cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, cascade_name))
    if cascade.empty():
        raise RuntimeError(f"Khong the tai Haar Cascade: {cascade_name}")
    face_cascades.append(cascade)
glasses_cascade = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_eye_tree_eyeglasses.xml")
)


def detect(img, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Return COCO detections with boxes mapped to the original image."""
    h, w = img.shape[:2]
    scale = SIZE / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255

    # YOLO11 ONNX output has 4 box values followed by one score per class.
    predictions = session.run(None, {session.get_inputs()[0].name: x})[0][0]
    if predictions.ndim != 2:
        raise RuntimeError(f"Unexpected YOLO output shape: {predictions.shape}")
    if predictions.shape[0] == 4 + len(COCO_CLASSES):
        predictions = predictions.T
    if predictions.shape[1] != 4 + len(COCO_CLASSES):
        raise RuntimeError(f"Unexpected YOLO output shape: {predictions.shape}")

    class_scores = predictions[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)
    candidates = []

    for class_id in np.unique(class_ids):
        selected = np.flatnonzero(
            (class_ids == class_id) & (scores >= confidence_threshold)
        )
        if not len(selected):
            continue
        cx, cy, bw, bh = predictions[selected, :4].T
        rects = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
        kept = cv2.dnn.NMSBoxes(
            rects.tolist(),
            scores[selected].tolist(),
            confidence_threshold,
            IOU_THRESHOLD,
        )
        for index in np.asarray(kept).reshape(-1):
            candidates.append((int(selected[int(index)]), int(class_id)))

    detections = []
    for index, class_id in candidates:
        cx, cy, bw, bh = predictions[index, :4]
        x1, y1 = cx - bw / 2, cy - bh / 2
        box = [
            (x1 - left) / scale,
            (y1 - top) / scale,
            (x1 + bw - left) / scale,
            (y1 + bh - top) / scale,
        ]
        detections.append({
            "box": [
                int(round(min(max(value, 0), bound)))
                for value, bound in zip(box, (w, h, w, h))
            ],
            "class_id": class_id,
            "class_name": COCO_CLASSES[class_id],
            "conf": round(float(scores[index]), 2),
        })
    return detections


def detect_faces(img):
    """Return frontal face boxes mapped to the original image."""
    h, w = img.shape[:2]
    scale = min(1.0, 1280 / max(h, w))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    raw_boxes = []
    for cascade in face_cascades:
        boxes = cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(18, 18),
        )
        raw_boxes.extend(boxes)

    if not glasses_cascade.empty():
        eye_boxes = glasses_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(16, 16),
        )
        for ex, ey, ew, eh in eye_boxes:
            raw_boxes.append((
                max(0, int(ex - ew * 1.2)),
                max(0, int(ey - eh * 1.8)),
                int(ew * 3.4),
                int(eh * 3.4),
            ))
    if not len(raw_boxes):
        return []

    rects = [[int(x), int(y), int(width), int(height)] for x, y, width, height in raw_boxes]
    kept = cv2.groupRectangles(rects * 2, groupThreshold=1, eps=0.25)
    if isinstance(kept, tuple):
        kept = kept[0]
    faces = []
    for x, y, width, height in kept:
        faces.append({
            "box": [
                max(0, int(round(x / scale))),
                max(0, int(round(y / scale))),
                min(w, int(round((x + width) / scale))),
                min(h, int(round((y + height) / scale))),
            ]
        })
    faces.sort(key=lambda face: face["box"][1])
    return faces


def filter_faces_inside_people(detections, faces):
    """Keep Haar faces that are likely frontal, even if YOLO missed the person."""
    person_boxes = [
        detection["box"]
        for detection in detections
        if detection["class_name"] == "person"
    ]
    if not person_boxes:
        return faces

    matched = []
    for face in faces:
        fx1, fy1, fx2, fy2 = face["box"]
        face_cx = (fx1 + fx2) / 2
        face_cy = (fy1 + fy2) / 2
        face_width = fx2 - fx1
        face_height = fy2 - fy1
        for px1, py1, px2, py2 in person_boxes:
            inside = (
                px1 <= face_cx <= px2
                and py1 - (py2 - py1) * 0.25 <= face_cy <= py2
                and face_width >= 4
                and face_height >= 4
            )
            if inside:
                matched.append(face)
                break
    return matched


def prioritize_faces(detections, faces):
    """Keep people in the object count and return matching faces for emphasis."""
    matched_faces = filter_faces_inside_people(detections, faces)
    return detections, matched_faces


def draw_detections(img, detections, faces):
    annotated = img.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (120, 240, 164), 2)
        label = f'{detection["class_name"]} {round(detection["conf"] * 100)}%'
        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (120, 240, 164),
            2,
            cv2.LINE_AA,
        )
    for face in faces:
        x1, y1, x2, y2 = face["box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (105, 189, 255), 3)
        cv2.putText(
            annotated,
            "Face",
            (x1, max(y1 - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (105, 189, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


def encode_image(img):
    success, encoded = cv2.imencode(".png", img)
    if not success:
        raise HTTPException(500, "Khong the ma hoa anh ket qua")
    return base64.b64encode(encoded).decode("ascii")


def validate_threshold(value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise HTTPException(422, "confidence_threshold phai nam trong khoang 0..1")


def validate_extension(file, allowed_extensions, description):
    extension = os.path.splitext(file.filename or "")[1].lower()
    if extension not in allowed_extensions:
        raise HTTPException(415, f"Chi chap nhan {description}")


def read_limited(file, limit):
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File lon hon {limit // (1024 * 1024)} MB")
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse(FRONTEND_URL)


@app.post("/api/detect/image")
@app.post("/detect/image", include_in_schema=False)
def detect_image(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(CONFIDENCE_THRESHOLD),
):
    validate_threshold(confidence_threshold)
    validate_extension(file, {".jpg", ".jpeg", ".png"}, "JPG hoac PNG")
    data = read_limited(file, MAX_IMAGE)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(400, "File khong phai anh JPG/PNG hop le")
    start = time.perf_counter()
    detections = detect(img, confidence_threshold)
    detections, faces = prioritize_faces(detections, detect_faces(img))
    annotated = draw_detections(img, detections, faces)
    return {
        "count": len(detections),
        "detections": detections,
        "faces": faces,
        "face_count": len(faces),
        "annotated_image_base64": encode_image(annotated),
        "annotated_image_mime": "image/png",
        "width": img.shape[1],
        "height": img.shape[0],
        "inference_ms": round((time.perf_counter() - start) * 1000),
    }


@app.post("/api/detect/video")
@app.post("/detect/video", include_in_schema=False)
def detect_video(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(CONFIDENCE_THRESHOLD),
):
    validate_threshold(confidence_threshold)
    validate_extension(file, {".mp4"}, "video MP4")
    data = read_limited(file, MAX_VIDEO)
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_path = os.path.join(tmp_dir, "input.mp4")
        intermediate_path = os.path.join(tmp_dir, "annotated.mp4")
        output_path = os.path.join(tmp_dir, "browser-compatible.mp4")
        with open(input_path, "wb") as tmp:
            tmp.write(data)
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            cap.release()
            raise HTTPException(400, "File khong phai video MP4 doc duoc")
        writer = None
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if (
                not np.isfinite(fps)
                or fps <= 0
                or width <= 0
                or height <= 0
                or expected_frames <= 0
            ):
                raise HTTPException(400, "Video co thong so khong hop le")
            if fps > MAX_VIDEO_FPS:
                raise HTTPException(413, f"Video vuot qua {MAX_VIDEO_FPS} FPS")
            if max(width, height) > MAX_VIDEO_DIMENSION:
                raise HTTPException(
                    413,
                    f"Do phan giai video vuot qua {MAX_VIDEO_DIMENSION}px moi chieu",
                )
            if expected_frames / fps > MAX_VIDEO_SECONDS:
                raise HTTPException(413, f"Video dai hon {MAX_VIDEO_SECONDS} giay")

            writer = cv2.VideoWriter(
                intermediate_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise HTTPException(500, "Khong the tao video MP4 ket qua")
            start = time.perf_counter()
            frame_counts = Counter()
            face_count = 0
            frames_processed = 0
            inference_frames = 0
            max_count = 0
            frame_stride = max(1, round(fps / VIDEO_INFERENCE_FPS))
            detections = []
            faces = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frames_processed >= MAX_VIDEO_FRAMES:
                    raise HTTPException(413, "Video vuot qua gioi han so khung hinh")
                if frame.shape[1] != width or frame.shape[0] != height:
                    raise HTTPException(422, "Kich thuoc khung hinh video khong dong nhat")
                if frames_processed % frame_stride == 0:
                    detections = detect(frame, confidence_threshold)
                    detections, faces = prioritize_faces(detections, detect_faces(frame))
                    frame_counts.update(detection["class_name"] for detection in detections)
                    face_count += len(faces)
                    max_count = max(max_count, len(detections))
                    inference_frames += 1
                writer.write(draw_detections(frame, detections, faces))
                frames_processed += 1
            inference_ms = round((time.perf_counter() - start) * 1000)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        if frames_processed == 0:
            raise HTTPException(400, "Video khong co khung hinh hop le")
        if not os.path.exists(intermediate_path):
            raise HTTPException(500, "Khong tao duoc video ket qua")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", input_path,
                    "-i", intermediate_path,
                    "-map", "1:v:0",
                    "-map", "0:a?",
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-movflags", "+faststart",
                    output_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as error:
            raise HTTPException(500, "Can cai ffmpeg de tao video ket qua") from error
        except subprocess.CalledProcessError as error:
            raise HTTPException(500, "Khong the chuyen ma video MP4 ket qua") from error
        if not os.path.exists(output_path):
            raise HTTPException(500, "Khong tao duoc video MP4 ket qua")
        output_size = os.path.getsize(output_path)
        if output_size == 0:
            raise HTTPException(500, "Video ket qua rong")
        if output_size > MAX_VIDEO_RESULT:
            raise HTTPException(
                413,
                f"Video ket qua vuot qua {MAX_VIDEO_RESULT_MB} MB",
            )
        with open(output_path, "rb") as output:
            annotated_video = base64.b64encode(output.read()).decode("ascii")
    return {
        "frames_processed": frames_processed,
        "inference_frames": inference_frames,
        "inference_fps": round(inference_frames / (frames_processed / fps), 2),
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "counts": [
            {"class_name": class_name, "count": count}
            for class_name, count in frame_counts.most_common()
        ],
        "face_count": face_count,
        "max_count": max_count,
        "annotated_video_base64": annotated_video,
        "annotated_video_mime": "video/mp4",
        "inference_ms": inference_ms,
    }
