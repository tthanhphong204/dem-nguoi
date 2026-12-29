# Kịch bản demo 10 phút

| Thời gian | Nội dung |
|---|---|
| 0:00–1:00 | Nêu bài toán, 80 lớp COCO và ưu tiên làm nổi bật khuôn mặt. Giới thiệu sơ đồ browser → Nginx → FastAPI → ONNX/Haar Cascade. |
| 1:00–2:00 | Chạy `docker compose up --build -d`, xem `docker compose ps` và health check. Chỉ ra host chỉ publish cổng frontend. |
| 2:00–4:00 | Mở `http://localhost:8080`, chọn một ảnh JPG/PNG, xem preview, điều chỉnh ngưỡng tin cậy, chạy nhận diện và giải thích khung/nhãn/kết quả. Khi chạy local không dùng Compose, mở `http://localhost:8000` (tự chuyển sang frontend ở `:5173`) hoặc mở trực tiếp `http://localhost:5173`. |
| 4:00–6:30 | Chọn MP4 ngắn, chạy xử lý; phát video đã vẽ khung và trình bày bảng lượt nhận diện theo lớp cùng khuôn mặt. Nêu giới hạn thời lượng, FPS, độ phân giải và kích thước. |
| 6:30–7:30 | Thử file sai định dạng hoặc vượt giới hạn; chỉ ra thông báo 4xx và trạng thái lỗi trên giao diện. |
| 7:30–8:30 | Mở DevTools Network hoặc Wireshark; giải thích multipart/form-data, HTTP trong local Compose, DNS service nội bộ và port mapping. |
| 8:30–9:30 | Khi chạy backend local, mở `/docs`; trong Compose kiểm tra health qua `docker compose exec frontend wget -qO- http://backend:8000/health`. Nêu model nạp một lần, test pytest, CORS allowlist và biến môi trường. |
| 9:30–10:00 | Tóm tắt Render backend/static site, rollback, điểm hạn chế Haar Cascade (mặt nghiêng/che khuất) và hướng cải tiến. |

## Chuẩn bị trước demo

- Khởi động Docker và chạy `docker compose up --build -d`; xác nhận backend/frontend healthy.
- Nếu Docker không chạy được, chạy backend ở `backend` bằng `uvicorn main:app --reload --port 8000` và frontend trong terminal khác bằng `npm run dev` tại `frontend`; mở `http://localhost:8000` hoặc `http://localhost:5173`.
- Chuẩn bị một ảnh hợp lệ có vật thể/khuôn mặt, một MP4 dưới giới hạn và một file sai định dạng.
- Chuẩn bị Wireshark filter phù hợp và không để lộ thông tin cá nhân trong capture.
- Nếu demo Render, kiểm tra URL, CORS và build env trước buổi trình bày.
