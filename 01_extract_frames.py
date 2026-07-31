#!/usr/bin/env python3
"""
Stage 1: Extract synchronized RGB + depth frame pairs from a .db3 recording.

- Aligns depth to color so every pixel corresponds between the two images.
- Samples frames at a target time interval (controls overlap for COLMAP).
- Rejects blurry framesvia variance-of-Laplacian sharpness scoring.
- Saves RGB as PNG, depth as 16-bit PNG in millimeters (standard convention).
- Saves camera intrinsics once (needed later for COLMAP + scale recovery).
- Writes an extraction log (kept/rejected, sharpness score, timestamp).

Usage:
    python 01_extract_frames.py captures/T01_d455f_20260721_011615.db3 \\
        --output-dir dataset/T01_d455f --interval 0.5 --blur-thresh 100
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


def parse_args():
    p = argparse.ArgumentParser(
        description="Extract frames from a .db3 recording")
    p.add_argument("db3_file", help="Path to the .db3 recording")
    p.add_argument("--output-dir", required=True,
                   help="Where to save extracted frames")
    p.add_argument("--interval", type=float, default=0.5,
                   help="Target seconds between kept frames (tune this against your walking "
                        "speed for ~60-80%% overlap; smaller = more overlap)")
    p.add_argument("--blur-thresh", type=float, default=100.0,
                   help="Minimum variance-of-Laplacian sharpness to keep a frame. "
                        "Lower this if too many frames are rejected; check the log first.")
    return p.parse_args()


def sharpness_score(gray_img):
    return cv2.Laplacian(gray_img, cv2.CV_64F).var()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    rgb_dir = out_dir / "rgb"
    depth_dir = out_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(args.db3_file, repeat_playback=False)
    profile = pipeline.start(config)

    # Align depth to color so pixel (u,v) means the same physical ray in both images.
    align = rs.align(rs.stream.color)

    color_profile = profile.get_stream(
        rs.stream.color).as_video_stream_profile()
    intr = color_profile.get_intrinsics()
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

    intrinsics = {
        "width": intr.width,
        "height": intr.height,
        "fx": intr.fx,
        "fy": intr.fy,
        "cx": intr.ppx,
        "cy": intr.ppy,
        # multiply raw depth units by this to get meters
        "depth_scale_m_per_unit": depth_scale,
    }
    with open(out_dir / "intrinsics.json", "w") as f:
        json.dump(intrinsics, f, indent=2)
    print(
        f"Saved intrinsics: fx={intr.fx:.2f} fy={intr.fy:.2f} cx={intr.ppx:.2f} cy={intr.ppy:.2f}")

    log_rows = []
    last_saved_t = None
    saved_count = 0
    frame_idx = 0

    print("Extracting frames...")
    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=1000)
            except RuntimeError:
                break  # end of file

            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            t = frames.get_timestamp() / 1000.0  # ms -> s
            frame_idx += 1

            if last_saved_t is not None and (t - last_saved_t) < args.interval:
                continue  # too soon since last kept frame

            color_img = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
            score = sharpness_score(gray)

            kept = score >= args.blur_thresh
            log_rows.append({"frame_idx": frame_idx, "timestamp_s": t,
                             "sharpness": score, "kept": kept})

            if not kept:
                continue

            # uint16, raw sensor units
            depth_img = np.asanyarray(depth_frame.get_data())

            name = f"frame_{saved_count:05d}"
            cv2.imwrite(str(rgb_dir / f"{name}.png"), color_img)
            cv2.imwrite(str(depth_dir / f"{name}.png"), depth_img)

            saved_count += 1
            last_saved_t = t

    finally:
        pipeline.stop()

    with open(out_dir / "extraction_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame_idx", "timestamp_s", "sharpness", "kept"])
        writer.writeheader()
        writer.writerows(log_rows)

    total_seen = len(log_rows)
    rejected = sum(1 for r in log_rows if not r["kept"])
    print(f"Done. Saved {saved_count} frame pairs (from {total_seen} candidates, "
          f"{rejected} rejected as blurry).")
    print(f"RGB: {rgb_dir}")
    print(f"Depth: {depth_dir}")
    print(f"Log: {out_dir / 'extraction_log.csv'}")

    if saved_count < 15:
        print("WARNING: fewer than 15 frames kept -- COLMAP may struggle. "
              "Check extraction_log.csv sharpness distribution; consider lowering --blur-thresh.")


if __name__ == "__main__":
    main()
