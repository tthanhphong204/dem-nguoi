# Đếm người bằng YOLO

Làm lần lượt trong WSL2 hoặc Linux. Xong bước nào, kiểm tra được thì mới sang bước sau.

## Bước 0: Cài công cụ
    sudo apt update && sudo apt install -y python3-venv python3-pip git curl dnsutils tcpdump unzip libgl1 libglib2.0-0
Cài thêm Node.js 22 (bằng nvm) và Docker Desktop (bật tích hợp WSL).

## Bước 1: Chạy backend
    cd backend
    python3 -m venv .venv && source .venv/bin/activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt -r requirements-export.txt
    python export.py        # chỉ cần chạy một lần, tạo yolo11n.onnx
    uvicorn main:app --reload --port 8000
Mở http://localhost:8000/docs và thử gửi một ảnh. Hoặc:

    curl -v -F "file=@anh.jpg" http://localhost:8000/detect/image

## Bước 2: Chạy frontend (mở terminal thứ hai)
    cd frontend
    npm install
    npm run dev
Mở http://localhost:5173, chọn ảnh, bấm "Đếm".

## Bước 3: Bắt gói tin
    sudo tcpdump -i lo -w anh.pcap port 8000
Trong lúc đó chạy lệnh curl ở bước 1, nhấn Ctrl+C rồi mở anh.pcap bằng Wireshark.
Cần tìm: bắt tay 3 bước (SYN, SYN-ACK, ACK), dòng POST, multipart/form-data, phản hồi JSON.

## Bước 4: Docker Compose (tắt hai terminal ở trên trước)
    docker compose up --build
Mở http://localhost:8080. Xem thêm:

    docker compose ps
    docker network ls
    docker compose exec frontend getent hosts backend
    ss -tlnp | grep -E '8000|8080'

## Bước 5: Đưa lên GitHub
Tạo một repo trống trên GitHub, rồi:

    git init && git add . && git commit -m "Dem nguoi bang YOLO"
    git branch -M main
    git remote add origin <URL-repo>
    git push -u origin main

## Bước 6: Deploy lên Render
1. Backend: New > Web Service, chọn repo, Root Directory = backend, Language = Docker, gói Free.
2. Frontend: New > Static Site, cùng repo, Root Directory = frontend,
   Build Command = npm install && npm run build, Publish Directory = dist,
   biến môi trường VITE_API_URL = URL của backend (không có dấu / ở cuối).
3. Vào backend, thêm biến ALLOWED_ORIGINS = URL của frontend (không có dấu / ở cuối).

Lần build đầu khá lâu vì phải tải PyTorch để xuất model. Nếu log báo hết bộ nhớ, xem mục Metrics của dịch vụ.

## Bước 7: Đo và viết báo cáo
    dig ten-backend.onrender.com
    curl -s -o /dev/null -w "DNS %{time_namelookup}s | TCP %{time_connect}s | TLS %{time_appconnect}s | Byte dau %{time_starttransfer}s | Tong %{time_total}s\n" -F "file=@anh.jpg" https://ten-backend.onrender.com/detect/image
Các mốc thời gian là cộng dồn từ lúc bắt đầu. Đo với ảnh 500 KB, 2 MB, 8 MB, mỗi cỡ 5 lần.
