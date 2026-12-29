# YOLO — phát hiện đối tượng

Ứng dụng nhận diện 80 lớp COCO bằng YOLO11n và dùng Haar Cascade để làm nổi bật khuôn mặt hướng gần chính diện. API trả ảnh/video MP4 đã vẽ khung, detections, độ tin cậy, số lượng và thời gian suy luận. Video mặc định chạy nhận diện 2 lần/giây rồi giữ kết quả gần nhất trên các khung xen giữa; ffmpeg xuất H.264/AAC và giữ âm thanh gốc nếu có. Giới hạn video mặc định là 10 giây, 30 FPS và cạnh dài 1920 px. Backend dùng FastAPI + ONNX Runtime trên CPU; giao diện dùng React + Vite.

## Kiến trúc và đường đi của dữ liệu

```text
Browser -- HTTP :8080 local / HTTPS :443 Render --> Nginx or Static Site
  |                                                  |
  | multipart/form-data                             | HTTP :8000 (Compose private network)
  +------------------------------------------------> FastAPI --> YOLO11n ONNX + Haar Cascade
                                                      |
  <-- JSON (detections + annotated media) ------------+
```

Trong Compose, chỉ Nginx frontend được publish ra host; backend chỉ truy cập được trên network nội bộ Docker. Trên Render, trình duyệt gọi Static Site và API qua HTTPS :443. Tệp đầu vào được giữ tạm trong bộ nhớ/thư mục tạm và tự xóa sau request.

| Bước | Luồng mạng cần trình bày |
|---|---|
| Chạy local | Trình duyệt truy cập `localhost:5173`; Vite proxy giữ nguyên `/api` và chuyển request HTTP tới `localhost:8000`. |
| Docker Compose | Host `127.0.0.1:8080` ánh xạ tới Nginx `:80`; Nginx phân giải DNS nội bộ tên `backend` và proxy HTTP `/api/` tới `backend:8000`. Backend không publish cổng ra host. |
| Render | Trình duyệt phân giải DNS domain frontend/backend, tạo TLS qua HTTPS :443. Static Site gọi backend khác origin; backend chỉ cho phép origin frontend cấu hình trong `ALLOWED_ORIGINS`. |
| Upload | `POST /api/detect/image` hoặc `/api/detect/video` dùng HTTP multipart/form-data. Backend giải mã bằng OpenCV, chạy model, vẽ khung, rồi trả JSON và media mã hóa Base64. |

Khi phân tích, nêu DNS, TCP/IP, HTTP, reverse proxy, port mapping và CORS. TLS mã hóa payload trên Render; Wireshark thường chỉ thấy metadata nếu không giải mã TLS. Các mốc `curl -w` là thời gian cộng dồn.

## 1. Cài công cụ

Trên Windows PowerShell, cài WSL2 và Ubuntu:

```powershell
wsl --install -d Ubuntu-24.04
```

Trong Ubuntu/WSL2:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip nodejs npm git curl dnsutils tcpdump wireshark libgl1 libglib2.0-0 ffmpeg
```

Nếu cài Docker Engine trong Ubuntu:

```bash
sudo apt install -y docker.io docker-compose-v2
sudo usermod -aG docker "$USER"
newgrp docker
```

Có thể dùng Docker Desktop với WSL2 integration thay cho Docker Engine trong WSL. Kiểm tra `python3 --version`, `node --version`, `git --version`, `docker compose version` và `wireshark --version`.

## 2. Chạy backend local

```bash
cd backend
# Xuất model trong môi trường riêng: Ultralytics có thể cài OpenCV khác với backend.
python3 -m venv .venv-export
source .venv-export/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-export.txt
python export.py
deactivate

# Backend dùng môi trường chỉ cài các dependency runtime đã khóa phù hợp.
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-test.txt
uvicorn main:app --reload --port 8000
```

`export.py` tải weights YOLO11n nếu chưa có và xuất ONNX. Giữ bước export trong `.venv-export` để dependency OpenCV do Ultralytics cài không ghi đè OpenCV runtime của backend. Model được nạp một lần khi backend khởi động. Có thể cấu hình `MODEL_PATH`, `CONFIDENCE_THRESHOLD`, `VIDEO_INFERENCE_FPS`, `MAX_IMAGE_MB`, `MAX_VIDEO_MB`, `MAX_VIDEO_SECONDS`, `MAX_VIDEO_FPS`, `MAX_VIDEO_DIMENSION` và `MAX_VIDEO_RESULT_MB`. Ngưỡng trên giao diện áp dụng trực tiếp cho mọi lớp. Khuôn mặt được vẽ làm nổi bật nhưng không xóa nhãn/người khỏi detections hay số đếm; một phát hiện Haar đơn lẻ cũng được giữ lại. Cài `ffmpeg` trên máy chạy backend để mã hóa video kết quả và ghép lại âm thanh gốc.

```bash
curl -v -F "file=@anh.jpg" -F "confidence_threshold=0.45" http://localhost:8000/api/detect/image
```

Ảnh chỉ nhận JPG/PNG; video chỉ nhận MP4. API trả 415 cho loại file không hỗ trợ, 413 khi quá giới hạn, 400/422 khi media không hợp lệ. Các file tạm được xóa sau request.

## 3. Chạy frontend local

Trong terminal khác, từ thư mục gốc:

```bash
cd frontend
npm ci
npm run dev
```

Mở `http://localhost:5173`, chọn JPG/PNG hoặc MP4, chỉnh ngưỡng tin cậy và chạy nhận diện. Vite chuyển `/api` tới backend `:8000`. Giao diện có preview, trạng thái xử lý, lỗi và kết quả media đã vẽ khung.
Khi mở `http://localhost:8000`, backend tự chuyển hướng sang giao diện frontend. `/health` vẫn là health check của API.

## 4. Chạy test

Từ thư mục `backend`, khi virtualenv đã kích hoạt:

```bash
python -m pytest -q
```

Các test bao gồm health, ảnh hợp lệ, validation upload, giữ người và khuôn mặt trong kết quả, ngưỡng tin cậy, lấy mẫu suy luận video và lệnh đóng gói MP4.

## 5. Chạy Docker Compose

Từ thư mục gốc:

```bash
cp .env.example .env
docker compose up --build -d
```

Mở `http://localhost:8080`. Chỉ cổng frontend được publish.

```bash
docker compose ps
docker network ls
docker compose exec frontend getent hosts backend
docker compose exec frontend wget -qO- http://backend:8000/health
docker compose logs --tail=100
```

Để dừng: `docker compose down`. Backend có health check, restart policy và không chạy bằng root.

## 6. Đưa mã nguồn lên GitHub

Tạo repository trống trên GitHub rồi thực hiện trong thư mục gốc:

```bash
git add .
git commit -m "Build YOLO object detection app"
git branch -M main
git remote add origin <URL-repo>  # bỏ qua nếu remote origin đã được cấu hình
git push -u origin main
```

Không commit `.venv`, `node_modules`, file `.pt` hoặc `.onnx`; Docker build tải weights và tạo ONNX riêng.

## 7. Deploy lên Render

Kết nối repository GitHub, chọn nhánh `main` và bật Auto-Deploy on Commit cho cả hai dịch vụ.

1. **Backend Web Service:** Root Directory `backend`, Runtime `Docker`, Health Check Path `/health`. Dockerfile dùng `PORT` do Render cung cấp và cài ffmpeg. Đặt `MODEL_PATH=/app/yolo11n.onnx`, `FRONTEND_URL` bằng URL frontend, các giới hạn, `CONFIDENCE_THRESHOLD` và `VIDEO_INFERENCE_FPS` (mặc định 2) theo nhu cầu. Đặt `ALLOWED_ORIGINS` chính xác bằng origin frontend, ví dụ `https://ten-frontend.onrender.com`, không có dấu `/` cuối và không dùng `*`.
2. **Frontend Static Site:** Root Directory `frontend`, Build Command `npm ci && npm run build`, Publish Directory `dist`. Đặt build-time `VITE_API_URL` thành URL backend, ví dụ `https://ten-backend.onrender.com` (không thêm `/api`), cùng `VITE_MAX_IMAGE_MB`, `VITE_MAX_VIDEO_MB`, `VITE_MAX_VIDEO_SECONDS`, `VITE_MAX_VIDEO_FPS`, `VITE_MAX_VIDEO_DIMENSION` và `VITE_CONFIDENCE_THRESHOLD` khớp backend.

Sau deploy, kiểm tra DevTools → Network để xác nhận request HTTPS tới API. Nếu đổi CORS hoặc build env, redeploy service tương ứng. Render plans có thể giới hạn CPU/RAM/thời gian xử lý video.

### Quay lại phiên bản trước

Trong Render Dashboard, mở service → Events/Deploys, chọn deploy trước đó và chọn Rollback. Có thể hoàn tác qua Git để tự deploy lại:

```bash
git revert <commit-can-hoan-tac>
git push origin main
```

## 8. Bắt gói và bằng chứng mạng

Trong Wireshark, chọn loopback khi chạy backend/frontend local (`tcp.port == 8000` hoặc `tcp.port == 5173`); với Compose, chọn interface loopback (`tcp.port == 8080`) hoặc bridge Docker để quan sát network nội bộ. Phân tích handshake TCP, HTTP multipart, response, port mapping và DNS service `backend`. Lưu bằng định dạng pcapng với tên `week2_<MSSV>.pcapng` và `week3_<MSSV>.pcapng`; ảnh chụp màn hình đặt tên có MSSV. Trên Render, payload được mã hóa bởi TLS.

15 câu hỏi cần trả lời trong `NETWORK.md` chưa có trong repository; cần chép nguyên câu hỏi/đề bài vào trước khi có thể trả lời và gắn bằng chứng đúng cho từng câu.

## API

- `GET /health` — health check.
- `POST /api/detect/image` — multipart `file` + `confidence_threshold` (0..1). Trả detections, faces, counts, `inference_ms` và `annotated_image_base64` (PNG).
- `POST /api/detect/video` — multipart `file` + `confidence_threshold` (0..1). Ghi toàn bộ frame MP4 nhưng chỉ chạy model/cascade theo `VIDEO_INFERENCE_FPS` (mặc định 2); các frame khác giữ kết quả gần nhất. Trả `annotated_video_base64` dạng H.264/AAC, âm thanh gốc nếu có, số lượt phát hiện trên frame suy luận, `inference_frames`, `inference_fps`, tổng `frames_processed` và thời gian suy luận.
- Cả endpoint detect đều giới hạn loại/kích thước đầu vào. Ngưỡng mặc định và giới hạn có thể cấu hình qua environment. Haar Cascade hoạt động tốt nhất với khuôn mặt gần chính diện.

## Sử dụng AI

Có sử dụng AI assistant (Copilot SDK) để hỗ trợ chỉnh sửa mã nguồn, kiểm tra lỗi và soạn tài liệu. Người nộp cần tự chạy lại, rà soát và chịu trách nhiệm với nội dung cuối cùng.
