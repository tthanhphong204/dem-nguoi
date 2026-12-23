import os
import tempfile
import time

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

MAX_IMAGE = 8 * 1024 * 1024    # 8 MB
MAX_VIDEO = 20 * 1024 * 1024   # 20 MB
MAX_SECONDS = 10
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
SIZE = 640
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession("yolo11n.onnx", options, providers=["CPUExecutionProvider"])


def detect(img):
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

    for class_id in np.unique(class_ids[scores >= CONFIDENCE_THRESHOLD]):
        selected = np.flatnonzero(
            (class_ids == class_id) & (scores >= CONFIDENCE_THRESHOLD)
        )
        cx, cy, bw, bh = predictions[selected, :4].T
        rects = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
        kept = cv2.dnn.NMSBoxes(
            rects.tolist(),
            scores[selected].tolist(),
            CONFIDENCE_THRESHOLD,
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


def read_limited(file, limit):
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File lon hon {limit // (1024 * 1024)} MB")
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect/image")
def detect_image(file: UploadFile = File(...)):
    data = read_limited(file, MAX_IMAGE)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(400, "Khong doc duoc anh")
    start = time.perf_counter()
    detections = detect(img)
    return {
        "count": len(detections),
        "detections": detections,
        "width": img.shape[1],
        "height": img.shape[0],
        "inference_ms": round((time.perf_counter() - start) * 1000),
    }


@app.post("/detect/video")
def detect_video(file: UploadFile = File(...)):
    data = read_limited(file, MAX_VIDEO)
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(data)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            cap.release()
            raise HTTPException(400, "Khong doc duoc video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25
        start = time.perf_counter()
        seconds, index = [], 0
        try:
            while cap.grab():
                second = int(index / fps)
                if second >= MAX_SECONDS:
                    break
                if second == len(seconds):
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    detections = detect(frame)
                    seconds.append({
                        "second": second,
                        "count": len(detections),
                        "detections": detections,
                    })
                index += 1
        finally:
            cap.release()
    if not seconds:
        raise HTTPException(400, "Khong doc duoc video")
    return {
        "seconds": seconds,
        "max_count": max(s["count"] for s in seconds),
        "inference_ms": round((time.perf_counter() - start) * 1000),
    }
