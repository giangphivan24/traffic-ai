"""Các hàm tiện ích dùng chung cho bộ test đơn giản trong test_v2/."""
from collections import Counter
from pathlib import Path
import re
import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent

# 5 lớp phương tiện trong tập COCO
VEHICLE_CLASSES = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
VEHICLE_CLASS_IDS = sorted(VEHICLE_CLASSES.keys())


def resolve_device(requested="auto"):
    """Chọn thiết bị suy luận: ưu tiên CUDA -> MPS (Apple Silicon) -> CPU."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_tracker_config(tracker_name):
    """Trả về đường dẫn tệp cấu hình tracker đã khóa cho camera cố định."""
    if tracker_name == "bytetrack":
        return str(ROOT_DIR / "configs" / "bytetrack_fixed.yaml")
    if tracker_name == "botsort":
        return str(ROOT_DIR / "configs" / "botsort_fixed.yaml")
    raise ValueError(f"Tracker không hỗ trợ: {tracker_name}")


def normalize_plate(text):
    """Viết hoa, bỏ khoảng trắng/dấu gạch/dấu chấm; không tự sửa O/0 hoặc B/8."""
    return re.sub(r"[\s.\-]", "", str(text or "").upper())


def is_common_vn_plate(text):
    """Kiểm tra nhanh mẫu biển dân sự phổ biến của Việt Nam."""
    clean = normalize_plate(text)
    return bool(re.fullmatch(r"\d{2}(?:[A-Z]\d{4,6}|[A-Z]{2}\d{4,5})", clean))


def compute_iou(box_a, box_b):
    """Tính độ giao trên hợp (IoU) và tỷ lệ phủ của box_a nằm trong box_b."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    iou = inter_area / max(1e-6, area_a + area_b - inter_area)
    cover_a = inter_area / area_a
    return iou, cover_a


def edit_distance(pred, target):
    """Tính khoảng cách chỉnh sửa Levenshtein để chấm CER."""
    prev_row = list(range(len(target) + 1))
    for i, ch_a in enumerate(pred, 1):
        curr_row = [i]
        for j, ch_b in enumerate(target, 1):
            curr_row.append(min(curr_row[-1] + 1, prev_row[j] + 1, prev_row[j - 1] + (ch_a != ch_b)))
        prev_row = curr_row
    return prev_row[-1]


def resize_preview(frame, max_width=1280):
    """Thu gọn chiều ngang khung hình để lưu video preview gọn nhẹ."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame.copy(), 1.0
    scale = max_width / float(w)
    resized = cv2.resize(frame, (max_width, int(round(h * scale))))
    return resized, scale


def open_video_writer(output_path, fps, width, height):
    """Mở bộ ghi video MP4 chuẩn."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, max(1.0, fps), (width, height))


def crop_box(frame, box, pad_ratio=0.0):
    """Cắt vùng ảnh từ khung hình gốc kèm nới lề nhẹ."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad_ratio, bh * pad_ratio
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(w, int(round(x2 + px)))
    cy2 = min(h, int(round(y2 + py)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None, (cx1, cy1, cx2, cy2)
    return frame[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2)


def is_good_plate_crop(plate_bgr, min_w=24, min_h=12, min_blur=35.0, min_contrast=18.0):
    """Lọc ảnh cắt biển quá nhỏ, quá mờ hoặc tương phản thấp trước khi gọi OCR."""
    if plate_bgr is None or plate_bgr.shape[1] < min_w or plate_bgr.shape[0] < min_h:
        return False
    # Phương sai Laplacian đo độ sắc nét (chống mờ), độ lệch chuẩn ảnh xám đo độ tương phản.
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_score = float(gray.std())
    return blur_score >= min_blur and contrast_score >= min_contrast


class PlateVoter:
    """Bỏ phiếu đa khung đơn giản theo Track ID (cần >= min_votes và >= min_ratio)."""

    def __init__(self, min_votes=3, min_ratio=0.75, min_score=0.80):
        self.min_votes = min_votes
        self.min_ratio = min_ratio
        self.min_score = min_score
        self.votes_by_track = {}
        self.confirmed_by_track = {}

    def add(self, track_id, raw_text, score):
        # Chỉ nhận phiếu đạt ngưỡng tin cậy và khớp định dạng biển VN phổ biến.
        text = normalize_plate(raw_text)
        if score < self.min_score or not is_common_vn_plate(text):
            return self.confirmed_by_track.get(track_id)
        history = self.votes_by_track.setdefault(track_id, [])
        history.append(text)
        # Xác nhận chuỗi khi chuỗi phổ biến nhất đủ số phiếu và đạt tỷ lệ đồng thuận.
        top_text, top_count = Counter(history).most_common(1)[0]
        if top_count >= self.min_votes and (top_count / len(history)) >= self.min_ratio:
            self.confirmed_by_track[track_id] = top_text
        return self.confirmed_by_track.get(track_id)

    def get(self, track_id):
        return self.confirmed_by_track.get(track_id)


class FastPlateOCR:
    """Đọc biển số 1 dòng và 2 dòng bằng CCT-S v2 ONNX trên CPU."""

    def __init__(self, model_dir=None, cpu_threads=2):
        import onnxruntime as ort
        import yaml

        model_dir = Path(model_dir) if model_dir else (ROOT_DIR / "models")
        cfg = yaml.safe_load((model_dir / "cct_s_v2_global_plate_config.yaml").read_text())
        self.width = int(cfg["img_width"])
        self.height = int(cfg["img_height"])
        self.slots = int(cfg["max_plate_slots"])
        self.alphabet = cfg["alphabet"]
        self.pad_char = cfg["pad_char"]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = cpu_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "cct_s_v2_global.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def read(self, plate_bgr):
        rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.width, self.height))
        probs = self.session.run(["plate"], {self.input_name: resized[None]})[0]
        probs = np.asarray(probs).reshape(self.slots, len(self.alphabet))
        # Giải mã ký tự xác suất cao nhất ở mỗi vị trí (slot), bỏ ký tự đệm và lấy điểm thấp nhất làm độ tin cậy chuỗi.
        text = "".join(self.alphabet[i] for i in probs.argmax(axis=1)).rstrip(self.pad_char)
        score = float(probs.max(axis=1)[: len(text)].min()) if text else 0.0
        return text, score
