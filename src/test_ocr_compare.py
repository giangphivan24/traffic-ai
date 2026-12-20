#!/usr/bin/env python3
"""Đối chứng OCR: FastPlateOCR (CCT-S v2) vs PaddleOCR, tách biển 1 dòng / 2 dòng (Bảng 5.8)."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from utils import FastPlateOCR, ROOT_DIR, edit_distance, normalize_plate


def split_two_line_plate(crop_bgr):
    """Tách ảnh biển 2 dòng theo tỷ lệ gối 48-52% cho PaddleOCR khi w/h < 2.2 và h >= 20 px."""
    h, w = crop_bgr.shape[:2]
    # Biển dài (w/h >= 2.2) hoặc ảnh quá thấp (< 20 px) giữ nguyên 1 dòng không tách.
    if w / max(1, h) >= 2.2 or h < 20:
        return [crop_bgr]
    return [crop_bgr[: int(round(h * 0.52)), :], crop_bgr[int(round(h * 0.48)) :, :]]


def build_paddle_reader(model_name, model_dir, cpu_threads):
    """Khởi tạo PaddleOCR trên CPU, tắt bộ phân loại hướng mặc định."""
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import TextRecognition

    kwargs = dict(model_name=model_name, device="cpu", cpu_threads=cpu_threads, enable_mkldnn=False)
    if model_dir and (model_dir / model_name).is_dir():
        kwargs["model_dir"] = str(model_dir / model_name)
    recognizer = TextRecognition(**kwargs)

    def read_fn(crop_bgr):
        rows = split_two_line_plate(crop_bgr)
        outputs = list(recognizer.predict(rows, batch_size=len(rows)))
        text = "".join(normalize_plate(item["rec_text"]) for item in outputs)
        score = min((float(item["rec_score"]) for item in outputs), default=0.0)
        return text, score

    return read_fn


def summarize_subset(records):
    if not records:
        return {"count": 0, "cer": None, "plate_accuracy": None}
    total_chars = sum(len(r["expected"]) for r in records)
    total_edits = sum(edit_distance(r["predicted"], r["expected"]) for r in records)
    exact_hits = sum(1 for r in records if r["predicted"] == r["expected"])
    return {
        "count": len(records),
        "cer": round(total_edits / max(1, total_chars), 4),
        "plate_accuracy": round(exact_hits / len(records), 4),
    }


def summarize_multiframe_voting(records):
    """Tính Plate Accuracy sau bỏ phiếu đa số theo track_id (nếu tệp nhãn có track_id)."""
    by_track = defaultdict(list)
    for r in records:
        if r["track_id"]:
            by_track[r["track_id"]].append(r)
    if not by_track:
        return {"tracks": 0, "plate_accuracy_after_voting": None}
    correct_tracks = 0
    for items in by_track.values():
        # Bỏ phiếu ngoại tuyến: chọn chuỗi dự đoán khác rỗng xuất hiện nhiều nhất trên các ảnh đã lọc của cùng Track ID.
        gt = Counter(x["expected"] for x in items).most_common(1)[0][0]
        pred = Counter(x["predicted"] for x in items if x["predicted"]).most_common(1)
        voted = pred[0][0] if pred else ""
        if voted == gt:
            correct_tracks += 1
    return {
        "tracks": len(by_track),
        "plate_accuracy_after_voting": round(correct_tracks / len(by_track), 4),
    }


def run_ocr_compare(args):
    with args.labels.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # Lọc các mẫu đã duyệt nhãn có expected_text
    samples = []
    for row in rows:
        expected = normalize_plate(row.get("expected_text", ""))
        status = row.get("review_status", "").strip().lower()
        if not expected or status in {"unreadable", "not_plate", "ignore"}:
            continue
        img_path = args.plates_dir / row["filename"]
        if not img_path.is_file():
            continue
        layout = row.get("layout", "").strip().lower()
        samples.append({
            "filename": row["filename"],
            "img_path": img_path,
            "expected": expected,
            "layout": layout,
            "track_id": row.get("track_id", "").strip(),
        })

    if not samples:
        raise ValueError(
            "Chưa có mẫu nào có expected_text hợp lệ trong labels.csv. "
            "Hãy điền cột expected_text (và layout: 1_line hoặc 2_line) rồi chạy lại."
        )

    readers = {}
    if "cct_s_v2" in args.models:
        cct = FastPlateOCR(cpu_threads=args.cpu_threads)
        readers["cct_s_v2"] = cct.read
    if "paddleocr" in args.models:
        readers[args.paddle_model] = build_paddle_reader(args.paddle_model, args.paddle_model_dir, args.cpu_threads)

    dummy_img = np.zeros((64, 128, 3), dtype=np.uint8)
    all_predictions = []
    report = {"total_samples": len(samples), "cpu_threads": args.cpu_threads, "models": {}}

    for model_label, read_fn in readers.items():
        print(f"Đang chấm mô hình: {model_label} ({len(samples)} ảnh)...")
        read_fn(dummy_img)  # warm-up loại trừ thời gian khởi tạo

        records = []
        total_ms = 0.0
        for item in samples:
            crop = cv2.imread(str(item["img_path"]))
            t0 = time.perf_counter()
            pred_raw, score = read_fn(crop)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += elapsed_ms
            pred = normalize_plate(pred_raw)
            rec = {
                "model": model_label,
                "filename": item["filename"],
                "track_id": item["track_id"],
                "layout": item["layout"],
                "expected": item["expected"],
                "predicted": pred,
                "score": round(score, 4),
                "ms": round(elapsed_ms, 2),
                "exact_match": pred == item["expected"],
            }
            records.append(rec)
            all_predictions.append(rec)

        one_line = [r for r in records if r["layout"] in {"1", "1_line", "1line"}]
        two_line = [r for r in records if r["layout"] in {"2", "2_line", "2line"}]
        report["models"][model_label] = {
            "avg_ms_per_plate": round(total_ms / len(records), 2),
            "overall": summarize_subset(records),
            "one_line": summarize_subset(one_line),
            "two_line": summarize_subset(two_line),
            "multiframe_voting": summarize_multiframe_voting(records),
        }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_predictions[0].keys()))
        writer.writeheader()
        writer.writerows(all_predictions)
    (args.output / "ocr_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Đã lưu kết quả OCR tại:", args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plates-dir", type=Path, required=True, help="Thư mục chứa các ảnh cắt biển số (.png)")
    parser.add_argument("--labels", type=Path, required=True, help="Tệp CSV chứa filename, expected_text, layout (1_line/2_line)")
    parser.add_argument("--models", nargs="+", choices=["cct_s_v2", "paddleocr"], default=["cct_s_v2", "paddleocr"])
    # Chương 5 (Bảng 5.8) thực nghiệm với hai cấu hình: PP-OCRv5_server_rec và PP-OCRv6_tiny_rec.
    parser.add_argument("--paddle-model", default="en_PP-OCRv5_mobile_rec", help="Tên model PaddleOCR (ví dụ PP-OCRv5_server_rec hoặc PP-OCRv6_tiny_rec)")
    parser.add_argument("--paddle-model-dir", type=Path, default=Path.home() / ".paddlex/official_models")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "results/ocr_compare")
    run_ocr_compare(parser.parse_args())


if __name__ == "__main__":
    main()
