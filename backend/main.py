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

app = FastAPI(title="Dem nguoi")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
SIZE = 640
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession("yolo11n.onnx", options, providers=["CPUExecutionProvider"])


def detect(img):
    """Tra ve danh sach khung nguoi. Lop 0 trong COCO la 'person'."""
    h, w = img.shape[:2]
    # Thu nho giu ti le, phan thua to mau xam cho du 640x640
    scale = SIZE / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255

    # Moi cot: cx, cy, w, h, roi diem cua 80 lop
    out = session.run(None, {session.get_inputs()[0].name: x})[0][0]
    keep = out[4] >= 0.25
    cx, cy, bw, bh = out[:4, keep]
    scores = out[4, keep]
    rects = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)

    boxes = []
    # NMS: bo cac khung trung nhau tren cung mot nguoi
    for i in cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), 0.35, 0.7):
        x1, y1, rw, rh = rects[i]
        box = [(x1 - left) / scale, (y1 - top) / scale,
               (x1 + rw - left) / scale, (y1 + rh - top) / scale]
        limit = [w, h, w, h]
        boxes.append({
            "box": [int(round(min(max(v, 0), m))) for v, m in zip(box, limit)],
            "conf": round(float(scores[i]), 2),
        })
    return boxes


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
    boxes = detect(img)
    return {
        "count": len(boxes),
        "boxes": boxes,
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
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        start = time.perf_counter()
        seconds, index = [], 0
        while cap.grab():
            second = int(index / fps)
            if second >= MAX_SECONDS:
                break
            if second == len(seconds):  # khung dau tien cua moi giay
                ok, frame = cap.retrieve()
                if not ok:
                    break
                seconds.append({"second": second, "count": len(detect(frame))})
            index += 1
        cap.release()
    if not seconds:
        raise HTTPException(400, "Khong doc duoc video")
    return {
        "seconds": seconds,
        "max_count": max(s["count"] for s in seconds),
        "inference_ms": round((time.perf_counter() - start) * 1000),
    }
