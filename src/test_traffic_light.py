#!/usr/bin/env python3
"""Đối chứng nhận diện tín hiệu đèn: Detector thuần vs Hybrid ROI + lọc thời gian (Bảng 5.10)."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from signals import SignalState, roi_colour, signal_observation
from utils import ROOT_DIR, compute_iou, open_video_writer, resize_preview, resolve_device

LIGHT_COLORS_BGR = {
    "red": (40, 40, 240),
    "yellow": (30, 220, 240),
    "green": (40, 220, 60),
    "off": (160, 160, 160),
    "wait_on": (230, 180, 40),
    "unknown": (200, 200, 200),
}


def box_in_regions(box_xyxy, frame_shape, regions):
    """Kiểm tra hộp phát hiện có nằm trong các vùng loại trừ bảng đếm ngược hay không."""
    h, w = frame_shape[:2]
    for reg in regions:
        rx1, ry1, rx2, ry2 = reg[0] * w, reg[1] * h, reg[2] * w, reg[3] * h
        _, cover = compute_iou(box_xyxy, (rx1, ry1, rx2, ry2))
        if cover >= 0.30:
            return True
    return False


def match_box_to_signal(box_xyxy, frame_shape, signals_cfg):
    """Ánh xạ hộp đèn phát hiện được vào cụm đèn ROI tương ứng."""
    h, w = frame_shape[:2]
    best_id, best_cover = None, 0.0
    for sig in signals_cfg:
        rx1, ry1, rx2, ry2 = sig["roi"][0] * w, sig["roi"][1] * h, sig["roi"][2] * w, sig["roi"][3] * h
        _, cover = compute_iou(box_xyxy, (rx1, ry1, rx2, ry2))
        if cover >= 0.25 and cover > best_cover:
            best_id, best_cover = sig["id"], cover
    return best_id


def infer_signals_on_frame(frame, light_model, cfg_data, mode, light_imgsz, light_conf, device):
    """Chạy detector đèn và (nếu hybrid) kết hợp phân tích màu theo dải vị trí bóng trong ROI."""
    signals_cfg = cfg_data.get("signals", [])
    exclusions = cfg_data.get("light_exclusions", [])
    colour_cfg = cfg_data.get("signal_colour", {})

    res = light_model.predict(frame, imgsz=light_imgsz, conf=light_conf, device=device, verbose=False)[0]
    dets_by_signal = {sig["id"]: [] for sig in signals_cfg}

    if res.boxes is not None and len(res.boxes) > 0:
        names = res.names
        for box, cid, conf in zip(
            res.boxes.xyxy.cpu().tolist(),
            res.boxes.cls.int().cpu().tolist(),
            res.boxes.conf.cpu().tolist(),
        ):
            # Loại bỏ hộp đèn nằm đè lên vùng bảng đếm ngược (>= 30%) rồi ánh xạ vào cụm đèn ROI (>= 25%).
            if exclusions and box_in_regions(box, frame.shape, exclusions):
                continue
            sid = match_box_to_signal(box, frame.shape, signals_cfg)
            if sid is not None:
                dets_by_signal[sid].append((box, names[cid], float(conf)))

    observations = {}
    for sig in signals_cfg:
        sid = sig["id"]
        colour_obs = None
        if mode == "hybrid":
            local_cfg = dict(colour_cfg, exclusions=exclusions, lamp_bands=sig.get("lamp_bands"))
            colour_obs = roi_colour(frame, sig["roi"], local_cfg)
        observations[sid] = signal_observation(dets_by_signal[sid], colour=colour_obs)
    return observations


def evaluate_on_annotations(args, light_model, cfg_data, device):
    """Chấm trực tiếp trên 24 khung hình (120 ô đèn) đã duyệt nhãn trong signal_labels.csv."""
    ann_dir = args.eval_annotations
    with (ann_dir / "signal_labels.csv").open(encoding="utf-8-sig") as f:
        gt_rows = [r for r in csv.DictReader(f) if r.get("review_status") == "reviewed" and r.get("label")]
    if not gt_rows:
        raise ValueError(
            "Chưa có ô đèn nào được đánh dấu review_status=reviewed trong signal_labels.csv."
        )

    with (ann_dir / "frames.csv").open(encoding="utf-8-sig") as f:
        frame_paths = {
            (r["clip"], r["frame_id"]): ann_dir / (r.get("image") or r["image_path"])
            for r in csv.DictReader(f)
        }

    obs_cache = {}
    total_ms = 0.0
    for key in sorted({(r["clip"], r["frame_id"]) for r in gt_rows}):
        frame = cv2.imread(str(frame_paths[key]))
        t0 = time.perf_counter()
        obs_cache[key] = infer_signals_on_frame(frame, light_model, cfg_data, args.mode, args.imgsz, args.conf, device)
        total_ms += (time.perf_counter() - t0) * 1000.0

    stats = {"reviewed_slots": len(gt_rows), "known_gt": 0, "correct": 0, "wrong": 0, "unknown": 0}
    for row in gt_rows:
        gt_lbl = row["label"].strip()
        if gt_lbl == "unknown":
            continue
        stats["known_gt"] += 1
        pred_lbl = obs_cache[(row["clip"], row["frame_id"])][row["signal_id"]]["label"]
        if pred_lbl == gt_lbl:
            stats["correct"] += 1
        elif pred_lbl == "unknown":
            stats["unknown"] += 1
        else:
            stats["wrong"] += 1

    stats["accuracy_including_unknown"] = round(stats["correct"] / max(1, stats["known_gt"]), 4)
    stats["avg_ms_per_frame"] = round(total_ms / max(1, len(obs_cache)), 2)
    stats["mode"] = args.mode
    stats["device"] = device

    args.output.mkdir(parents=True, exist_ok=True)
    out_file = args.output / f"eval_signals_{args.mode}.json"
    out_file.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("Đã lưu kết quả chấm đèn tại:", out_file)


def run_on_video(args, light_model, cfg_data, device):
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    signals_cfg = cfg_data.get("signals", [])
    states = {sig["id"]: SignalState(confirm_seconds=0.12, hold_seconds=0.75) for sig in signals_cfg}

    run_tag = f"{args.source.parent.name}_{args.source.stem}"
    out_dir = args.output / f"light_{args.mode}_{run_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    frame_idx = 0
    processed = 0
    total_ms = 0.0
    status_counts = {"confirmed_or_observed": 0, "held": 0, "unknown": 0}

    print(f"Chạy đèn: mode={args.mode} | device={device} | video={args.source.name}")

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

        # Chỉ đo thời gian hàm quan sát đèn từng khung hình; bộ lọc thời gian SignalState chạy ngay sau đó.
        t0 = time.perf_counter()
        obs_map = infer_signals_on_frame(frame, light_model, cfg_data, args.mode, args.imgsz, args.conf, device)
        total_ms += (time.perf_counter() - t0) * 1000.0
        processed += 1

        cur_states = {}
        for sig in signals_cfg:
            sid = sig["id"]
            st = states[sid].update(obs_map[sid], seconds)
            cur_states[sid] = st
            # Gộp pending và unknown vào nhóm unknown khi thống kê phân bố trạng thái trên video.
            if st["status"] in {"observed", "confirmed"}:
                status_counts["confirmed_or_observed"] += 1
            elif st["status"] == "held":
                status_counts["held"] += 1
            else:
                status_counts["unknown"] += 1

        if args.save_video:
            preview, _ = resize_preview(frame)
            ph, pw = preview.shape[:2]
            for sig in signals_cfg:
                sid = sig["id"]
                st = cur_states[sid]
                rx1, ry1, rx2, ry2 = [int(round(v)) for v in (sig["roi"][0] * pw, sig["roi"][1] * ph, sig["roi"][2] * pw, sig["roi"][3] * ph)]
                color = LIGHT_COLORS_BGR.get(st["label"], (200, 200, 200))
                cv2.rectangle(preview, (rx1, ry1), (rx2, ry2), color, 2)
                cv2.putText(preview, f"{sid}:{st['label']}", (rx1, min(ph - 10, ry2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            hud = f"Frame {frame_idx} | light mode={args.mode}"
            cv2.putText(preview, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if writer is None:
                writer = open_video_writer(out_dir / "preview.mp4", fps, pw, ph)
            writer.write(preview)

    cap.release()
    if writer is not None:
        writer.release()

    summary = {
        "video": args.source.name,
        "mode": args.mode,
        "device": device,
        "processed_frames": processed,
        "avg_ms_per_frame": round(total_ms / max(1, processed), 2),
        "signal_slot_statuses": status_counts,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Đã lưu kết quả tại:", out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT_DIR / "samples/my_camera_traffic_light/rtsp_01.mp4")
    parser.add_argument("--mode", choices=["detector", "hybrid"], default="hybrid")
    parser.add_argument("--light-weights", type=Path, default=ROOT_DIR / "models/traffic_light_best.pt")
    parser.add_argument("--camera-config", type=Path, default=ROOT_DIR / "cameras/my_camera_gd1_count.json")
    parser.add_argument("--eval-annotations", type=Path, help="Thư mục analysis/gd1_evaluation để chấm 120 ô đèn")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "results/traffic_light")
    args = parser.parse_args()

    device = resolve_device(args.device)
    light_model = YOLO(str(args.light_weights))
    cfg_data = json.loads(args.camera_config.read_text(encoding="utf-8"))

    if args.eval_annotations:
        evaluate_on_annotations(args, light_model, cfg_data, device)
    else:
        run_on_video(args, light_model, cfg_data, device)


if __name__ == "__main__":
    main()
