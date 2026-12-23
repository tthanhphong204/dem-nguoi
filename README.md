# YOLO — phát hiện đối tượng

Ứng dụng nhận diện 80 lớp đối tượng COCO bằng YOLO11n đã huấn luyện sẵn. Ảnh được trả về với khung, nhãn và độ tin cậy; video được lấy mẫu một khung hình ở đầu mỗi giây trong tối đa 10 giây đầu. Backend dùng FastAPI + ONNX Runtime trên CPU, giao diện dùng React + Vite.

## Kiến trúc và đường đi của dữ liệu

```text
Trình duyệt ──tệp multipart/form-data──> Frontend / reverse proxy
                                             │
                                             └──HTTP──> FastAPI
                                                          │
                                                          ├── giải mã ảnh/video
                                                          ├── YOLO11n ONNX
                                                          └── JSON detections ──> Trình duyệt
```

Tệp xem trước được tạo bằng `URL.createObjectURL` ở trình duyệt. Khi bấm **Phát hiện đối tượng**, trình duyệt mới gửi tệp đến backend. Backend không lưu tệp tải lên lâu dài.

| Bước | Luồng mạng cần trình bày |
|---|---|
| Chạy local | Trình duyệt truy cập `localhost:5173`; Vite chuyển `/api` đến `localhost:8000`. Hai tiến trình trao đổi HTTP qua loopback. `localhost` được phân giải cục bộ, không cần DNS Internet. |
| Gửi tệp | `fetch` gửi `POST /api/detect/image` hoặc `/api/detect/video`; nội dung là `multipart/form-data` có boundary. FastAPI đọc phần `file`, giải mã bằng OpenCV, chạy ONNX rồi trả JSON. Phân biệt thời gian xử lý model với tổng thời gian trình duyệt (gồm truyền dữ liệu và chờ phản hồi). |
| Docker Compose | Cổng host `8080` được ánh xạ vào Nginx frontend cổng `80`. Nginx tra cứu tên service `backend` bằng DNS nội bộ Docker và proxy `/api/` đến `backend:8000` trên bridge network. Trình duyệt chỉ giao tiếp cùng origin `localhost:8080`; DNS `backend` không được phân giải từ máy host. |
| Cloud | Trình duyệt tra DNS cho domain frontend/backend. HTTPS thiết lập TLS tới dịch vụ công khai; request multipart đi tới frontend hoặc trực tiếp tới API tùy cấu hình. Bản Static Site dưới đây gọi thẳng backend khác origin, nên backend cần cho phép origin frontend qua CORS. Phản hồi JSON đi ngược lại trình duyệt. |

Khi báo cáo, chỉ ra địa chỉ IP/cổng ở từng chặng, vai trò DNS, TCP/IP, HTTP, reverse proxy, NAT/port mapping và CORS. Trên cloud, TLS mã hóa payload: Wireshark thường chỉ thấy metadata như IP, cổng, thời gian và kích thước, không đọc được nội dung HTTP nếu không có giải mã TLS. Không xem các mốc `curl -w` là độ trễ riêng lẻ: các mốc đó cộng dồn từ lúc bắt đầu.

## 1. Chạy backend local

Cần Python 3.11, Git, curl và các thư viện hệ thống cho OpenCV:

```bash
sudo apt update
sudo apt install -y python3.11-venv python3-pip git curl dnsutils tcpdump libgl1 libglib2.0-0
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-export.txt
python export.py
uvicorn main:app --reload --port 8000
```

`export.py` tải YOLO11n pretrained nếu chưa có và xuất `yolo11n.onnx`. Hai file model bị loại khỏi Git; Docker tự tải/export model khi build. Mở `http://localhost:8000/docs` để xem API. Thử upload một ảnh:

```bash
curl -v -F "file=@anh.jpg" http://localhost:8000/detect/image
```

API giới hạn ảnh 8 MB, video 20 MB. Video đầu vào cần là định dạng OpenCV đọc được; MP4/WebM được khuyến nghị.

## 2. Chạy frontend local

Trong terminal khác, từ thư mục gốc:

```bash
cd frontend
npm install
npm run dev
```

Mở `http://localhost:5173`, chọn ảnh hoặc video rồi chạy nhận diện. Vite dev proxy chuyển `/api` sang backend ở cổng 8000; mở DevTools → Network để xem URL, phương thức, request payload, response JSON và thời gian.

## 3. Quan sát gói tin local

Khi backend local đang chạy, mở terminal khác:

```bash
sudo tcpdump -i lo -nn -w local.pcap port 8000
```

Gửi request bằng lệnh `curl` ở bước 1, nhấn `Ctrl+C`, rồi mở `local.pcap` trong Wireshark. Dùng bộ lọc `tcp.port == 8000`; quan sát bắt tay TCP (SYN, SYN-ACK, ACK), request POST, multipart body và phản hồi JSON. HTTP trên loopback chưa mã hóa, nên chỉ bắt gói trên máy/luồng thử nghiệm của nhóm.

## 4. Chạy Docker Compose

Cài Docker Engine/Compose hoặc Docker Desktop có tích hợp WSL2. Từ thư mục gốc:

```bash
docker compose up --build
```

Mở `http://localhost:8080`. Lệnh kiểm tra:

```bash
docker compose ps
docker network ls
docker compose exec frontend getent hosts backend
docker compose exec frontend wget -qO- http://backend:8000/health
ss -tlnp | grep -E '8000|8080'
```

Muốn bắt lưu lượng Docker trên Linux, dùng `sudo tcpdump -i any -nn port 8000`; đối chiếu cổng publish của host với địa chỉ bridge/container. Docker Desktop/WSL2 có thể thêm một lớp mạng ảo nên interface quan sát và địa chỉ nguồn có thể khác Linux cài trực tiếp.

## 5. Đưa mã nguồn lên GitHub

Tạo repository trống rồi thực hiện trong thư mục gốc:

```bash
git add .
git commit -m "Build YOLO object detection app"
git branch -M main
git remote add origin <URL-repo>  # bỏ qua nếu remote origin đã được cấu hình
git push -u origin main
```

Không commit `.venv`, `node_modules`, file `.pt` hoặc `.onnx`; Docker build tải weights và tạo ONNX riêng.

## 6. Deploy lên Render

Tạo hai dịch vụ từ cùng repository:

1. **Backend:** New → Web Service, chọn repository; Root Directory `backend`, Runtime `Docker`. Đặt Health Check Path là `/health`. Trong Environment, đặt `ALLOWED_ORIGINS` thành URL của frontend, ví dụ `https://ten-frontend.onrender.com` (không có dấu `/` cuối). Docker image build stage cài Ultralytics/PyTorch và xuất ONNX; lần build đầu có thể lâu và cần đủ bộ nhớ build.
2. **Frontend:** New → Static Site; Root Directory `frontend`, Build Command `npm install && npm run build`, Publish Directory `dist`. Đặt biến build-time `VITE_API_URL` bằng URL backend, ví dụ `https://ten-backend.onrender.com` (không có dấu `/` cuối).

Sau khi deploy, mở URL frontend và xác nhận trong DevTools → Network rằng request gửi trực tiếp tới domain backend bằng HTTPS và nhận JSON. Nếu trình duyệt báo CORS, kiểm tra `ALLOWED_ORIGINS` có khớp origin frontend chính xác không; sau khi đổi biến, redeploy backend. Gói miễn phí/giới hạn tài nguyên và thời gian khởi động nguội tùy nền tảng, có thể làm request đầu tiên chậm.

## 7. Đo và phân tích

Thay domain bằng domain backend đang chạy:

```bash
dig ten-backend.onrender.com
curl -s -o /dev/null \
  -w 'DNS %{time_namelookup}s | TCP %{time_connect}s | TLS %{time_appconnect}s | Byte đầu %{time_starttransfer}s | Tổng %{time_total}s\n' \
  -F "file=@anh.jpg" https://ten-backend.onrender.com/detect/image
```

Đo lặp lại ít nhất 5 lần với ảnh khoảng 0.5 MB, 2 MB, 8 MB. Ghi rõ phép đo đầu/cuối là cộng dồn, phân biệt DNS, kết nối, TLS, thời gian đến byte đầu và tổng thời gian. So sánh `inference_ms` trong JSON với tổng thời gian ở trình duyệt/curl; giải thích chênh lệch bằng upload, mạng, giải mã, hàng đợi và thời gian phản hồi. Có thể dùng DevTools để xem kích thước request/response và thời gian chờ.

## API

- `GET /health` — kiểm tra backend.
- `POST /detect/image` — multipart field `file`; trả `count`, kích thước ảnh, thời gian xử lý và `detections` gồm `class_name`, `class_id`, `conf` và `box` dạng `[x1, y1, x2, y2]` theo pixel ảnh gốc.
- `POST /detect/video` — multipart field `file`; trả danh sách `seconds`, mỗi giây gồm số lượng và detections của khung hình mẫu, cùng `max_count`.
