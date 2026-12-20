#!/usr/bin/env python3
"""Test phát hiện xe (YOLO26n/s), theo dõi (ByteTrack/BoT-SORT) và đếm qua vạch (Bảng 5.3, 5.4)."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from counting import LineCounter
from utils import (
    ROOT_DIR,
    VEHICLE_CLASSES,
    VEHICLE_CLASS_IDS,
    get_tracker_config,
    open_video_writer,
    resize_preview,
    resolve_device,
)


def draw_count_lines(frame, lines, scale):
    h, w = frame.shape[:2]
    for line in lines:
        (x1, y1), (x2, y2) = line["points"]
        p1 = (int(round(x1 * w)), int(round(y1 * h)))
        p2 = (int(round(x2 * w)), int(round(y2 * h)))
        cv2.line(frame, p1, p2, (0, 220, 255), 2)
        cv2.putText(frame, line["id"], (p1[0] + 6, p1[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)


def run_vehicle_test(args):
    device = resolve_device(args.device)
    tracker_cfg = get_tracker_config(args.tracker)
    model = YOLO(str(args.vehicle_weights))

    # Tải cấu hình vạch đếm nếu có
    count_lines = []
    if args.camera_config and str(args.camera_config).lower() != "none" and args.camera_config.is_file():
        cfg_data = json.loads(args.camera_config.read_text(encoding="utf-8"))
        count_lines = cfg_data.get("count_lines", [])
    counter = LineCounter(count_lines) if count_lines else None

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    run_tag = f"{args.source.parent.name}_{args.source.stem}"
    out_dir = args.output / f"{args.vehicle_weights.stem}_{args.tracker}_{run_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    frame_idx = 0
    processed_frames = 0
    total_infer_ms = 0.0
    unique_tracks = set()
    track_class_votes = {}
    count_events = []

    print(f"Chạy: model={args.vehicle_weights.name} | tracker={args.tracker} | device={device} | video={args.source.name}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        seconds = frame_idx / fps
        if seconds < args.start_seconds:
            continue
        if args.max_frames > 0 and processed_frames >= args.max_frames:
            break

        # Chỉ đo thời gian bước phát hiện + theo dõi (không tính bước cắt vạch và ghi video preview).
        t0 = time.perf_counter()
        result = model.track(
            frame,
            imgsz=args.imgsz,
            conf=args.conf,
            classes=VEHICLE_CLASS_IDS,
            persist=True,
            tracker=tracker_cfg,
            device=device,
            verbose=False,
        )[0]
        total_infer_ms += (time.perf_counter() - t0) * 1000.0
        processed_frames += 1

        tracks_for_count = []
        preview, scale = resize_preview(frame) if args.save_video else (None, 1.0)

        if result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            cls_ids = result.boxes.cls.int().cpu().tolist()
            track_ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [None] * len(cls_ids)

            for box, cid, tid in zip(boxes_xyxy, cls_ids, track_ids):
                cls_name = VEHICLE_CLASSES.get(cid, str(cid))
                if tid is not None:
                    unique_tracks.add(tid)
                    # Làm mượt nhãn loại xe bằng bầu chọn đa số theo từng Track ID qua các khung hình.
                    votes = track_class_votes.setdefault(tid, Counter())
                    votes[cls_name] += 1
                    smooth_cls = votes.most_common(1)[0][0]
                    obs_count = sum(votes.values())
                    tracks_for_count.append((tid, box.tolist(), smooth_cls, obs_count))
                else:
                    smooth_cls = cls_name

                if preview is not None:
                    x1, y1, x2, y2 = [int(round(v * scale)) for v in box]
                    cv2.rectangle(preview, (x1, y1), (x2, y2), (50, 220, 50), 2)
                    label = f"ID {tid} {smooth_cls}" if tid is not None else smooth_cls
                    cv2.putText(preview, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 220, 50), 2)

        if counter is not None:
            for tid, vbox, smooth_cls, obs_count in tracks_for_count:
                count_events.extend(counter.update(tid, vbox, smooth_cls, obs_count, seconds, frame.shape))

        if preview is not None:
            if count_lines:
                draw_count_lines(preview, count_lines, scale)
            hud = f"Frame {frame_idx} | {args.vehicle_weights.stem} + {args.tracker} | IDs: {len(unique_tracks)} | Count: {len(count_events)}"
            cv2.putText(preview, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if writer is None:
                writer = open_video_writer(out_dir / "preview.mp4", fps, preview.shape[1], preview.shape[0])
            writer.write(preview)

    cap.release()
    if writer is not None:
        writer.release()

    if count_events:
        with (out_dir / "counts.csv").open("w", newline="", encoding="utf-8") as f:
            csv_writer = csv.DictWriter(f, fieldnames=list(count_events[0].keys()))
            csv_writer.writeheader()
            csv_writer.writerows(count_events)

    counts_by_dir = Counter(f"{ev['line_id']}:{ev['direction']}" for ev in count_events)
    counts_by_class = Counter(ev["vehicle_class"] for ev in count_events)
    avg_ms = round(total_infer_ms / max(1, processed_frames), 2)

    summary = {
        "video": args.source.name,
        "vehicle_weights": args.vehicle_weights.name,
        "tracker": args.tracker,
        "device": device,
        "imgsz": args.imgsz,
        "processed_frames": processed_frames,
        "avg_ms_per_frame": avg_ms,
        "avg_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "unique_track_ids": len(unique_tracks),
        "total_count_events": len(count_events),
        "counts_by_direction": dict(counts_by_dir),
        "counts_by_class": dict(counts_by_class),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Đã lưu kết quả tại:", out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT_DIR / "samples/my_camera_traffic_light/rtsp_01.mp4")
    parser.add_argument("--vehicle-weights", type=Path, default=ROOT_DIR / "models/yolo26s.pt")
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")
    parser.add_argument("--camera-config", type=Path, default=ROOT_DIR / "cameras/my_camera_gd1_count.json")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "results/vehicles_track")
    run_vehicle_test(parser.parse_args())


if __name__ == "__main__":
    main()
