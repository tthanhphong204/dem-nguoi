from ultralytics import YOLO

# Tai model da huan luyen san va xuat sang ONNX
YOLO("yolo11n.pt").export(format="onnx", imgsz=640)
