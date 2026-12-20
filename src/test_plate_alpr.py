#!/usr/bin/env python3
"""Đối chứng định vị biển số 2 tầng (cascade cắt vùng xe) vs toàn khung + OCR CCT-S v2 (Bảng 5.7)."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from utils import (
    FastPlateOCR,
    PlateVoter,
    ROOT_DIR,
    VEHICLE_CLASSES,
    VEHICLE_CLASS_IDS,
    compute_iou,
    crop_box,
    get_tracker_config,
    is_good_plate_crop,
    normalize_plate,
    open_video_writer,
    resize_preview,
    resolve_device,
)


def assign_plate_to_vehicle(plate_box, vehicle_items):
    """Ghép hộp biển (toàn khung) vào xe chứa nó có tỷ lệ phủ lớn nhất."""
    best_tid, best_cover = None, 0.0
    for tid, vbox, _ in vehicle_items:
        _, cover = compute_iou(plate_box, vbox)
        if cover >= 0.60 and cover > best_cover:
            best_tid, best_cover = tid, cover
    return best_tid


def run_plate_alpr(args):
    device = resolve_device(args.device)
    tracker_cfg = get_tracker_config(args.tracker)
    veh_model = YOLO(str(args.vehicle_weights))
    plate_model = YOLO(str(args.plate_weights))
    ocr = FastPlateOCR()
    voter = PlateVoter(min_votes=3, min_ratio=0.75, min_score=args.ocr_score)

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    run_tag = f"{args.source.parent.name}_{args.source.stem}"
    out_dir = args.output / f"plate_{args.mode}_{run_tag}"
    plates_dir = out_dir / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    frame_idx = 0
    processed = 0
    veh_ms_sum = plate_ms_sum = ocr_ms_sum = 0.0
    total_plates_found = 0
    assigned_plates = 0
    saved_reads = []
    last_ocr_sec_by_track = {}

    print(f"Chạy ALPR: mode={args.mode} | device={device} | video={args.source.name}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        seconds = frame_idx / fps
        if seconds < args.start_seconds:
            continue
        if args.max_frames > 0 and processed >= args.max_frames:
            break

        # 1. Phát hiện và theo dõi phương tiện
        t0 = time.perf_counter()
        v_res = veh_model.track(
            frame,
            imgsz=args.vehicle_imgsz,
            conf=0.1,
            classes=VEHICLE_CLASS_IDS,
            persist=True,
            tracker=tracker_cfg,
            device=device,
            verbose=False,
        )[0]
        veh_ms_sum += (time.perf_counter() - t0) * 1000.0
        processed += 1

        vehicles = []
        if v_res.boxes is not None and len(v_res.boxes) > 0:
            v_boxes = v_res.boxes.xyxy.cpu().numpy()
            v_cls = v_res.boxes.cls.int().cpu().tolist()
            v_ids = v_res.boxes.id.int().cpu().tolist() if v_res.boxes.id is not None else [None] * len(v_cls)
            for box, cid, tid in zip(v_boxes, v_cls, v_ids):
                if tid is not None:
                    vehicles.append((tid, box.tolist(), VEHICLE_CLASSES.get(cid, str(cid))))

        # 2. Định vị biển số: chế độ 2 tầng (cascade) hoặc toàn khung (full)
        plate_hits = []  # Danh sách (track_id, plate_box_xyxy, plate_conf)
        t1 = time.perf_counter()
        if args.mode == "cascade":
            # Chỉ cắt vùng các xe chưa xác nhận biển, đủ kích thước (>= 45 px) và đến nhịp lấy mẫu OCR.
            crops, meta = [], []
            for tid, vbox, _ in vehicles:
                if voter.get(tid) is not None:
                    continue
                if seconds - last_ocr_sec_by_track.get(tid, -999.0) < args.ocr_interval:
                    continue
                if (vbox[2] - vbox[0]) < 45 or (vbox[3] - vbox[1]) < 45:
                    continue
                vcrop, (ox1, oy1, _, _) = crop_box(frame, vbox, pad_ratio=0.08)
                if vcrop is not None:
                    crops.append(vcrop)
                    meta.append((tid, ox1, oy1))

            # Gom lô batch_size ảnh xe để suy luận cỡ 320, lấy tối đa 1 biển điểm cao nhất rồi quy về tọa độ khung gốc.
            for start in range(0, len(crops), args.batch_size):
                batch_crops = crops[start : start + args.batch_size]
                batch_meta = meta[start : start + args.batch_size]
                p_results = plate_model.predict(
                    batch_crops, imgsz=320, conf=args.plate_conf, device=device, verbose=False
                )
                for p_res, (tid, ox1, oy1) in zip(p_results, batch_meta):
                    if p_res.boxes is None or len(p_res.boxes) == 0:
                        continue
                    best_i = int(p_res.boxes.conf.argmax())
                    px1, py1, px2, py2 = p_res.boxes.xyxy[best_i].cpu().tolist()
                    pconf = float(p_res.boxes.conf[best_i])
                    plate_hits.append((tid, [px1 + ox1, py1 + oy1, px2 + ox1, py2 + oy1], pconf))
        else:
            # Chế độ toàn khung: tìm biển trực tiếp trên cả ảnh (cỡ 960) rồi ghép vào xe có độ phủ >= 60%.
            p_res = plate_model.predict(
                frame, imgsz=args.full_imgsz, conf=args.plate_conf, device=device, verbose=False
            )[0]
            if p_res.boxes is not None and len(p_res.boxes) > 0:
                for pbox, pconf in zip(p_res.boxes.xyxy.cpu().tolist(), p_res.boxes.conf.cpu().tolist()):
                    tid = assign_plate_to_vehicle(pbox, vehicles)
                    plate_hits.append((tid, pbox, float(pconf)))
        plate_ms_sum += (time.perf_counter() - t1) * 1000.0

        total_plates_found += len(plate_hits)
        assigned_plates += sum(1 for tid, _, _ in plate_hits if tid is not None)

        # 3. Đọc OCR, bỏ phiếu đa khung và lưu ảnh crop ra đĩa (đồng hồ t2 đo trọn khối này).
        t2 = time.perf_counter()
        for idx_p, (tid, pbox, pconf) in enumerate(plate_hits):
            if tid is not None and (seconds - last_ocr_sec_by_track.get(tid, -999.0) < args.ocr_interval):
                continue
            pcrop, _ = crop_box(frame, pbox, pad_ratio=0.05)
            if not is_good_plate_crop(pcrop):
                continue
            raw_text, ocr_score = ocr.read(pcrop)
            if tid is not None:
                last_ocr_sec_by_track[tid] = seconds
                confirmed = voter.add(tid, raw_text, ocr_score)
            else:
                confirmed = None

            crop_name = f"f{frame_idx:05d}_t{tid if tid is not None else 0}_{idx_p}.png"
            cv2.imwrite(str(plates_dir / crop_name), pcrop)
            saved_reads.append({
                "filename": crop_name,
                "frame_id": frame_idx,
                "track_id": tid if tid is not None else "",
                "plate_conf": round(pconf, 4),
                "raw_text": normalize_plate(raw_text),
                "ocr_score": round(ocr_score, 4),
                "confirmed_text": confirmed or "",
                "expected_text": "",
                "layout": "",
                "review_status": "unreviewed",
            })
        ocr_ms_sum += (time.perf_counter() - t2) * 1000.0

        # 4. Vẽ preview nếu bật --save-video
        if args.save_video:
            preview, scale = resize_preview(frame)
            for tid, vbox, cls_name in vehicles:
                x1, y1, x2, y2 = [int(round(v * scale)) for v in vbox]
                plate_txt = voter.get(tid)
                color = (40, 220, 40) if plate_txt else (220, 180, 40)
                cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
                tag = f"ID {tid} {cls_name}" + (f" | {plate_txt}" if plate_txt else "")
                cv2.putText(preview, tag, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            for _, pbox, _ in plate_hits:
                px1, py1, px2, py2 = [int(round(v * scale)) for v in pbox]
                cv2.rectangle(preview, (px1, py1), (px2, py2), (0, 255, 255), 2)
            hud = f"Frame {frame_idx} | mode={args.mode} | Confirmed plates: {len(voter.confirmed_by_track)}"
            cv2.putText(preview, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if writer is None:
                writer = open_video_writer(out_dir / "preview.mp4", fps, preview.shape[1], preview.shape[0])
            writer.write(preview)

    cap.release()
    if writer is not None:
        writer.release()

    if saved_reads:
        with (out_dir / "reads.csv").open("w", newline="", encoding="utf-8") as f:
            csv_writer = csv.DictWriter(f, fieldnames=list(saved_reads[0].keys()))
            csv_writer.writeheader()
            csv_writer.writerows(saved_reads)

    n = max(1, processed)
    summary = {
        "video": args.source.name,
        "mode": args.mode,
        "device": device,
        "processed_frames": processed,
        "avg_vehicle_ms": round(veh_ms_sum / n, 2),
        "avg_plate_ms": round(plate_ms_sum / n, 2),
        "avg_ocr_ms": round(ocr_ms_sum / n, 2),
        "avg_total_ms": round((veh_ms_sum + plate_ms_sum + ocr_ms_sum) / n, 2),
        "total_plates_found": total_plates_found,
        "assigned_to_vehicle": assigned_plates,
        "assignment_ratio": round(assigned_plates / max(1, total_plates_found), 4),
        "ocr_crops_saved": len(saved_reads),
        "confirmed_tracks": len(voter.confirmed_by_track),
        "confirmed_plates_sample": dict(list(voter.confirmed_by_track.items())[:15]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Đã lưu kết quả tại:", out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT_DIR / "samples/my_camera/rtsp_01.mp4")
    parser.add_argument("--mode", choices=["cascade", "full"], default="cascade")
    parser.add_argument("--vehicle-weights", type=Path, default=ROOT_DIR / "models/yolo26s.pt")
    parser.add_argument("--plate-weights", type=Path, default=ROOT_DIR / "best.pt")
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")
    parser.add_argument("--vehicle-imgsz", type=int, default=640)
    parser.add_argument("--full-imgsz", type=int, default=960)
    parser.add_argument("--plate-conf", type=float, default=0.35)
    parser.add_argument("--ocr-score", type=float, default=0.80)
    parser.add_argument("--ocr-interval", type=float, default=0.4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "results/plate_alpr")
    run_plate_alpr(parser.parse_args())


if __name__ == "__main__":
    main()
