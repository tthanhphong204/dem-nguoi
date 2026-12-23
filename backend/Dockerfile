# Giai doan 1: dung Ultralytics de xuat model sang ONNX
FROM python:3.11-slim AS export
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-export.txt export.py ./
RUN pip install --no-cache-dir -r requirements-export.txt && python export.py

# Giai doan 2: image chay that, khong can PyTorch nen nhe hon nhieu
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=export /app/yolo11n.onnx .
COPY main.py .
EXPOSE 8000
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
