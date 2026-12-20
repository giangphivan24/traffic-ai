# Hệ thống Giám sát và Phân tích Giao thông Thông minh (Giai đoạn 1 – ĐACN)

Repository này lưu trữ mã nguồn thực nghiệm, cấu hình mẫu, notebook huấn luyện sạch và các tệp kết quả tổng hợp của **Giai đoạn 1 (Đồ án chuyên ngành – ĐACN)** tại Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách khoa – ĐHQG TP.HCM.

## 1. Phạm vi của Giai đoạn 1

Mã nguồn trong repository phục vụ các thí nghiệm phân tích video đơn camera đã báo cáo ở Chương 5, gồm:

- Phát hiện, theo dõi phương tiện (`YOLO26n`/`YOLO26s` + `ByteTrack`/`BoT-SORT`) và đếm lượt qua vạch theo hướng.
- Định vị biển số (`YOLO26m`, hai phương án 2 tầng `cascade` và toàn khung `full`) cùng đối chứng nhận dạng ký tự OCR (`FastPlateOCR CCT-S v2`, `PaddleOCR PP-OCRv5_server_rec` và `PP-OCRv6_tiny_rec`).
- Nhận diện tín hiệu đèn giao thông (`YOLO26n` huấn luyện trên S2TLD kết hợp đọc màu HSV theo ROI và bộ lọc pha theo thời gian).
- Bản demo tổng hợp đơn luồng ghép nối các bước phân tích trên cùng tệp video.

Các phân hệ **đánh giá tình trạng giao thông, phát hiện vi phạm và lập hồ sơ chờ duyệt, truy vết hành trình đa camera (Re-ID), cơ sở dữ liệu, Backend API (FastAPI), Media Proxy (MediaMTX) và Web Dashboard** dừng ở mức thiết kế trong ĐACN và dự kiến xây dựng, tích hợp ở **Giai đoạn 2 (Luận văn tốt nghiệp – LVTN)**.

## 2. Cấu trúc thư mục và ánh xạ với báo cáo

```text
.
├── src/          # Mã nguồn thực nghiệm (từ test_v2/)
├── configs/      # Cấu hình tracker cố định (ByteTrack, BoT-SORT)
├── notebooks/    # Notebook huấn luyện sạch (biển số và tín hiệu đèn)
├── results/      # Các tệp JSON/CSV/biểu đồ tổng hợp kết quả Chương 5
└── requirements.txt
```

Ánh xạ các kịch bản chính với Chương 5 của báo cáo:

| Tệp trong `src/` | Chức năng | Đối chiếu báo cáo |
|---|---|---|
| `test_vehicles_track.py` | Phát hiện xe, theo dõi (`ByteTrack` vs `BoT-SORT`) và đếm qua vạch | Mục 5.3 (Bảng 5.3, 5.4) |
| `test_plate_alpr.py` | Đối chứng định vị biển số 2 tầng (`cascade`) vs toàn khung (`full`) | Mục 5.4 (Bảng 5.7) |
| `test_ocr_compare.py` | Đối chứng OCR (`CCT-S v2` vs `PaddleOCR`), tách biển 1 dòng / 2 dòng | Mục 5.4 (Bảng 5.8) |
| `test_traffic_light.py` | Đối chứng nhận diện đèn (`detector` vs `hybrid` ROI + lọc thời gian) | Mục 5.5 (Bảng 5.10) |
| `demo_full.py` | Demo tổng hợp đơn luồng (Xe + Đếm + Biển/OCR + Đèn) | Mục 5.3 (Bảng 5.5) |
| `counting.py`, `signals.py`, `utils.py` | Module đếm qua vạch, đọc màu/lọc pha đèn, bỏ phiếu OCR và tiện ích chung | Chương 4 & 5 |

## 3. Cài đặt và chạy thử

### Cài đặt môi trường

Yêu cầu Python 3.10+ (báo cáo thực nghiệm trên Python 3.12, macOS Apple M4 với PyTorch MPS và CPU):

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Lưu ý về trọng số và dữ liệu đầu vào

Repository không đính kèm các tệp trọng số kích thước lớn (`.pt`, `.onnx`) và video đầu vào. Để chạy thử kịch bản trên video của bạn, hãy chuẩn bị trọng số tương ứng và truyền rõ đường dẫn `--source`, `--camera-config` và `--output` riêng để không ghi đè các tệp kết quả tổng hợp trong `results/`:

```bash
# Ví dụ chạy bản demo tổng hợp
python src/demo_full.py \
  --source /path/to/video.mp4 \
  --vehicle-weights /path/to/yolo26s.pt \
  --plate-weights /path/to/best.pt \
  --light-weights /path/to/traffic_light_best.pt \
  --camera-config /path/to/camera_config.json \
  --plate-mode cascade --tracker bytetrack --light-mode hybrid \
  --max-frames 250 --output results/review_demo
```

## 4. Chính sách dữ liệu và quyền riêng tư

Để tuân thủ quy định về bảo vệ dữ liệu cá nhân (Luật số 91/2025/QH15) và phạm vi sử dụng dữ liệu nghiên cứu nội bộ, repository này **không** bao gồm:

- Video giao thông thực tế, khung hình gốc chưa che mờ, ảnh crop biển số hoặc tệp nhãn chứa chuỗi biển số xe thật (`labels.csv`).
- Đường dẫn camera trực tiếp (`rtsp://`), địa chỉ IP hoặc cấu hình định vị camera nội bộ.
