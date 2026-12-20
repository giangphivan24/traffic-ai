#!/usr/bin/env python3
"""Demo đơn luồng dễ hiểu: chạy nối tiếp Xe + Tracking + Đếm + Biển/OCR + Tín hiệu đèn."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from counting import LineCounter
from signals import SignalState
from test_plate_alpr import assign_plate_to_vehicle
from test_traffic_light import LIGHT_COLORS_BGR, infer_signals_on_frame
from utils import (
    FastPlateOCR,
    PlateVoter,
    ROOT_DIR,
    VEHICLE_CLASSES,
    VEHICLE_CLASS_IDS,
    crop_box,
    get_tracker_config,
    is_good_plate_crop,
    open_video_writer,
    resize_preview,
    resolve_device,
)


def run_demo(args):
    device = resolve_device(args.device)
    tracker_cfg = get_tracker_config(args.tracker)
    veh_model = YOLO(str(args.vehicle_weights))
    plate_model = YOLO(str(args.plate_weights))
    ocr = FastPlateOCR()
    voter = PlateVoter(min_votes=3, min_ratio=0.75, min_score=0.80)

    cfg_data = json.loads(args.camera_config.read_text(encoding="utf-8")) if args.camera_config.is_file() else {}
    signals_cfg = cfg_data.get("signals", [])
    count_lines = cfg_data.get("count_lines", [])
    counter = LineCounter(count_lines) if count_lines else None

    light_model = YOLO(str(args.light_weights)) if (not args.no_light and signals_cfg) else None
    light_states = {sig["id"]: SignalState(confirm_seconds=0.12, hold_seconds=0.75) for sig in signals_cfg}

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    run_tag = f"{args.source.parent.name}_{args.source.stem}"
    out_dir = args.output / f"demo_{args.plate_mode}_{run_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None

    frame_idx = 0
    processed = 0
    total_ms = 0.0
    last_ocr_sec = {}
    track_class_votes = {}
    count_events = []

    print(f"Demo full: plate={args.plate_mode} | tracker={args.tracker} | light={not args.no_light} | device={device}")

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

        # Bắt đầu đo tổng thời gian 4 bước phân tích nối tiếp (không gồm đọc tệp và ghi video preview).
        t_start = time.perf_counter()

        # 1. Phát hiện và theo dõi xe
        v_res = veh_model.track(
            frame, imgsz=640, conf=0.1, classes=VEHICLE_CLASS_IDS,
            persist=True, tracker=tracker_cfg, device=device, verbose=False,
        )[0]
        vehicles = []
        tracks_for_count = []
        if v_res.boxes is not None and len(v_res.boxes) > 0:
            v_boxes = v_res.boxes.xyxy.cpu().numpy()
            v_cls = v_res.boxes.cls.int().cpu().tolist()
            v_ids = v_res.boxes.id.int().cpu().tolist() if v_res.boxes.id is not None else [None] * len(v_cls)
            for box, cid, tid in zip(v_boxes, v_cls, v_ids):
                cls_name = VEHICLE_CLASSES.get(cid, str(cid))
                if tid is not None:
                    votes = track_class_votes.setdefault(tid, Counter())
                    votes[cls_name] += 1
                    smooth_cls = votes.most_common(1)[0][0]
                    vehicles.append((tid, box.tolist(), smooth_cls))
                    tracks_for_count.append((tid, box.tolist(), smooth_cls, sum(votes.values())))

        # 2. Đếm phương tiện qua vạch
        if counter is not None:
            for tid, vbox, smooth_cls, obs_count in tracks_for_count:
                count_events.extend(counter.update(tid, vbox, smooth_cls, obs_count, seconds, frame.shape))

        # 3. Định vị biển số và OCR đa khung
        plate_hits = []
        if args.plate_mode == "cascade":
            crops, meta = [], []
            for tid, vbox, _ in vehicles:
                if voter.get(tid) is not None or (seconds - last_ocr_sec.get(tid, -999.0) < 0.4):
                    continue
                if (vbox[2] - vbox[0]) < 45 or (vbox[3] - vbox[1]) < 45:
                    continue
                vcrop, (ox1, oy1, _, _) = crop_box(frame, vbox, pad_ratio=0.08)
                if vcrop is not None:
                    crops.append(vcrop)
                    meta.append((tid, ox1, oy1))
            for i in range(0, len(crops), 8):
                p_list = plate_model.predict(crops[i : i + 8], imgsz=320, conf=0.35, device=device, verbose=False)
                for p_res, (tid, ox1, oy1) in zip(p_list, meta[i : i + 8]):
                    if p_res.boxes is not None and len(p_res.boxes) > 0:
                        k = int(p_res.boxes.conf.argmax())
                        px1, py1, px2, py2 = p_res.boxes.xyxy[k].cpu().tolist()
                        plate_hits.append((tid, [px1 + ox1, py1 + oy1, px2 + ox1, py2 + oy1]))
        else:
            p_res = plate_model.predict(frame, imgsz=960, conf=0.35, device=device, verbose=False)[0]
            if p_res.boxes is not None and len(p_res.boxes) > 0:
                for pbox in p_res.boxes.xyxy.cpu().tolist():
                    plate_hits.append((assign_plate_to_vehicle(pbox, vehicles), pbox))

        for tid, pbox in plate_hits:
            if tid is None or (seconds - last_ocr_sec.get(tid, -999.0) < 0.4):
                continue
            pcrop, _ = crop_box(frame, pbox, pad_ratio=0.05)
            if is_good_plate_crop(pcrop):
                raw_txt, ocr_score = ocr.read(pcrop)
                last_ocr_sec[tid] = seconds
                voter.add(tid, raw_txt, ocr_score)

        # 4. Nhận diện tín hiệu đèn (nếu bật)
        cur_signals = {}
        if light_model is not None:
            obs_map = infer_signals_on_frame(frame, light_model, cfg_data, args.light_mode, 1280, 0.35, device)
            for sig in signals_cfg:
                sid = sig["id"]
                cur_signals[sid] = light_states[sid].update(obs_map[sid], seconds)

        total_ms += (time.perf_counter() - t_start) * 1000.0
        processed += 1

        # 5. Vẽ video preview
        preview, scale = resize_preview(frame)
        ph, pw = preview.shape[:2]
        for line in count_lines:
            (x1, y1), (x2, y2) = line["points"]
            cv2.line(preview, (int(x1 * pw), int(y1 * ph)), (int(x2 * pw), int(y2 * ph)), (0, 220, 255), 2)
        for tid, vbox, cls_name in vehicles:
            x1, y1, x2, y2 = [int(round(v * scale)) for v in vbox]
            ptxt = voter.get(tid)
            color = (40, 220, 40) if ptxt else (220, 180, 40)
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
            tag = f"ID {tid} {cls_name}" + (f" | {ptxt}" if ptxt else "")
            cv2.putText(preview, tag, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        for sig in signals_cfg:
            if sig["id"] in cur_signals:
                st = cur_signals[sig["id"]]
                rx1, ry1, rx2, ry2 = [int(round(v)) for v in (sig["roi"][0] * pw, sig["roi"][1] * ph, sig["roi"][2] * pw, sig["roi"][3] * ph)]
                col = LIGHT_COLORS_BGR.get(st["label"], (200, 200, 200))
                cv2.rectangle(preview, (rx1, ry1), (rx2, ry2), col, 2)
                cv2.putText(preview, f"{sig['id']}:{st['label']}", (rx1, min(ph - 10, ry2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

        hud = f"Frame {frame_idx} | Count: {len(count_events)} | Plates: {len(voter.confirmed_by_track)}"
        cv2.putText(preview, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if writer is None:
            writer = open_video_writer(out_dir / "preview.mp4", fps, pw, ph)
        writer.write(preview)

    cap.release()
    if writer is not None:
        writer.release()

    avg_ms = round(total_ms / max(1, processed), 2)
    summary = {
        "video": args.source.name,
        "device": device,
        "plate_mode": args.plate_mode,
        "tracker": args.tracker,
        "light_enabled": not args.no_light,
        "processed_frames": processed,
        "avg_total_ms": avg_ms,
        "avg_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "total_count_events": len(count_events),
        "confirmed_plates": len(voter.confirmed_by_track),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Đã lưu video demo tại:", out_dir / "preview.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT_DIR / "samples/my_camera_traffic_light/rtsp_01.mp4")
    parser.add_argument("--plate-mode", choices=["cascade", "full"], default="cascade")
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")
    parser.add_argument("--light-mode", choices=["detector", "hybrid"], default="hybrid")
    parser.add_argument("--no-light", action="store_true")
    parser.add_argument("--vehicle-weights", type=Path, default=ROOT_DIR / "models/yolo26s.pt")
    parser.add_argument("--plate-weights", type=Path, default=ROOT_DIR / "best.pt")
    parser.add_argument("--light-weights", type=Path, default=ROOT_DIR / "models/traffic_light_best.pt")
    parser.add_argument("--camera-config", type=Path, default=ROOT_DIR / "cameras/my_camera_gd1_count.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "results/demo_full")
    run_demo(parser.parse_args())


if __name__ == "__main__":
    main()
