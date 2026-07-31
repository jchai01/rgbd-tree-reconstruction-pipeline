#!/usr/bin/env python3
"""
D455f capture script for tree DBH data collection.

Records synchronized RGB + depth to a .db3 file (current librealsense
recording format), with exposure locked before recording starts (avoids
auto-exposure hunting mid-loop), and writes a metadata JSON sidecar
alongside it.

Shows a live preview window (color + colorized depth side by side) so
you can check framing/coverage while walking. Press 'q' in the preview
window to stop, or Ctrl+C in the terminal. Pass --no-preview for
headless use with no display attached.

IR/infrared stream is disabled to keep file size down since it's not
needed for the CSF -> RANSAC pipeline.

Usage:
    python record_d455f.py --tree-id T01 --output-dir ./captures --notes "shade, oak"
"""

import argparse
import json
import time
import datetime
from pathlib import Path

import numpy as np
import cv2
import pyrealsense2 as rs


def parse_args():
    p = argparse.ArgumentParser(description="D455f tree capture")
    p.add_argument("--tree-id", required=True,
                   help="Tree identifier, e.g. T01")
    p.add_argument("--output-dir", default="./captures",
                   help="Where to save .bag + metadata")
    p.add_argument("--duration", type=float, default=None,
                   help="Recording length in seconds. If omitted, stop with Ctrl+C.")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--warmup-frames", type=int, default=30,
                   help="Frames to let auto-exposure settle before locking it")
    p.add_argument("--exposure-step", type=float, default=0.85,
                   help="Multiplier applied to exposure each calibration iteration when "
                        "clipping is above target (e.g. 0.85 = reduce by 15% per step)")
    p.add_argument("--target-clip-pct", type=float, default=10.0,
                   help="Stop reducing exposure once clipped-pixel percentage is at or "
                        "below this value")
    p.add_argument("--clip-threshold", type=int, default=250,
                   help="Pixel value (0-255) above which a channel counts as clipped")
    p.add_argument("--max-exposure-iterations", type=int, default=15,
                   help="Max calibration steps before giving up and using best found")
    p.add_argument("--notes", default="100",
                   help="Free-text notes, e.g. lighting/species")
    p.add_argument("--serial", default=None,
                   help="Camera serial number, if you have multiple RealSense devices")
    p.add_argument("--no-preview", action="store_true",
                   help="Disable the live GUI preview window (useful if no display is attached)")
    return p.parse_args()


def make_preview(color_frame, depth_frame, colorizer, frame_count, recording, elapsed):
    color_img = np.asanyarray(color_frame.get_data())
    depth_img = np.asanyarray(colorizer.colorize(depth_frame).get_data())
    combined = np.hstack((color_img, depth_img))

    status = f"REC  {elapsed:5.1f}s  frames:{frame_count}" if recording else "WARM-UP (locking exposure)"
    color_bgr_status = (0, 0, 255) if recording else (0, 200, 200)
    cv2.putText(combined, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_bgr_status, 2)
    cv2.putText(combined, "press 'q' to stop", (10, combined.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return combined


def find_device(serial=None):
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise RuntimeError(
            "No RealSense devices found. Check the USB connection.")
    if serial:
        for d in devices:
            if d.get_info(rs.camera_info.serial_number) == serial:
                return d
        raise RuntimeError(f"No device with serial {serial} found. "
                           f"Available: {[d.get_info(rs.camera_info.serial_number) for d in devices]}")
    dev = devices[0]
    print(f"Using device: {dev.get_info(rs.camera_info.name)} "
          f"(serial {dev.get_info(rs.camera_info.serial_number)})")
    return dev


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"{args.tree_id}_d455f_{timestamp}"
    bag_path = out_dir / f"{session_id}.db3"
    meta_path = out_dir / f"{session_id}.json"

    device = find_device(args.serial)
    serial = device.get_info(rs.camera_info.serial_number)

    # --- Configure streams (color + depth only, no IR) ---
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, args.width,
                         args.height, rs.format.z16, args.fps)
    config.enable_stream(rs.stream.color, args.width,
                         args.height, rs.format.bgr8, args.fps)

    profile = pipeline.start(config)
    color_sensor = profile.get_device().first_color_sensor()

    # --- SOFTWARE-BASED EXPOSURE LOCK FOR LINUX ---
    print("Initializing manual exposure adjustment for Linux...")
    if color_sensor.supports(rs.option.enable_auto_exposure):
        color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    if color_sensor.supports(rs.option.enable_auto_white_balance):
        color_sensor.set_option(rs.option.enable_auto_white_balance, 0)

    # Start exposure at 150.0 (15ms)
    locked_exposure = 150.0
    color_sensor.set_option(rs.option.exposure, locked_exposure)
    exp_range = color_sensor.get_option_range(rs.option.exposure)

    colorizer = rs.colorizer()
    warmup_start = time.time()

    # Dynamic Warm-up Loop: Step exposure toward optimal average brightness
    for i in range(args.warmup_frames):
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()

        if color_frame:
            img = np.asanyarray(color_frame.get_data())
            mean_bright = np.mean(img)

            # Adjust exposure step-by-step to reach target average brightness (~110)
            if mean_bright < 80:
                locked_exposure *= 1.15
            elif mean_bright > 130:
                locked_exposure *= 0.85

            locked_exposure = max(exp_range.min, min(
                exp_range.max, locked_exposure))
            color_sensor.set_option(rs.option.exposure, locked_exposure)

        if not args.no_preview:
            depth_frame = frames.get_depth_frame()
            if color_frame and depth_frame:
                img_preview = make_preview(
                    color_frame, depth_frame, colorizer, i, False, time.time() - warmup_start)
                cv2.imshow("D455f capture", img_preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Aborted during warm-up.")
                    pipeline.stop()
                    cv2.destroyAllWindows()
                    return

    locked_wb = color_sensor.get_option(
        rs.option.white_balance) if color_sensor.supports(rs.option.white_balance) else None

    min_exposure = max(exp_range.min, 10.0)

    print(
        f"Initial exposure converged to {locked_exposure:.1f}. Calibrating to reduce clipping...")
    for iteration in range(args.max_exposure_iterations):
        color_sensor.set_option(rs.option.exposure, locked_exposure)

        # Let a couple of frames pass so the new exposure setting actually takes effect
        for _ in range(10):
            frames = pipeline.wait_for_frames()

        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        img = np.asanyarray(color_frame.get_data())
        clipped_pct = 100 * \
            np.sum(np.any(img >= args.clip_threshold, axis=2)) / \
            (img.shape[0] * img.shape[1])
        print(
            f"  iteration {iteration+1}: exposure={locked_exposure:.1f}, clipped={clipped_pct:.1f}%")

        if not args.no_preview:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                preview_img = make_preview(
                    color_frame, depth_frame, colorizer, iteration, False, 0)
                cv2.imshow("D455f capture", preview_img)
                cv2.waitKey(1)

        if clipped_pct <= args.target_clip_pct:
            print(
                f"  Clipping at or below target ({args.target_clip_pct}%). Done.")
            break
        if locked_exposure <= min_exposure:
            print(f"  WARNING: hit minimum exposure ({min_exposure}) without reaching target "
                  f"clipping. Scene may be too bright even at minimum exposure -- consider "
                  f"shooting in shade, or accept this as the best achievable.")
            break
        locked_exposure = max(
            locked_exposure * args.exposure_step, min_exposure)
    else:
        print(f"  Reached max iterations ({args.max_exposure_iterations}) without hitting "
              f"target clipping -- using best exposure found.")

    color_sensor.set_option(rs.option.exposure, locked_exposure)
    print(f"Locked color exposure at {locked_exposure:.1f}"
          + (f", white balance at {locked_wb}" if locked_wb is not None else ""))

    pipeline.stop()

    # --- Restart pipeline, this time recording to .bag ---
    config.enable_record_to_file(str(bag_path))
    print(f"Recording to {bag_path}")

    rec_profile = pipeline.start(config)

    # RE-APPLY locked settings to the new pipeline instance!
    rec_color_sensor = rec_profile.get_device().first_color_sensor()
    rec_color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    rec_color_sensor.set_option(rs.option.exposure, locked_exposure)
    if rec_color_sensor.supports(rs.option.enable_auto_white_balance):
        rec_color_sensor.set_option(rs.option.enable_auto_white_balance, 0)
        if locked_wb is not None:
            rec_color_sensor.set_option(rs.option.white_balance, locked_wb)

    print(f"Locked recording exposure at {locked_exposure:.1f}")

    start_time = time.time()
    frame_count = 0
    try:
        while True:
            frames = pipeline.wait_for_frames()
            frame_count += 1
            elapsed = time.time() - start_time

            if not args.no_preview:
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if color_frame and depth_frame:
                    img = make_preview(
                        color_frame, depth_frame, colorizer, frame_count, True, elapsed)
                    cv2.imshow("D455f capture", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\nStopped by user (q).")
                        break

            if args.duration is not None and elapsed >= args.duration:
                break
    except KeyboardInterrupt:
        print("\nStopped by user (Ctrl+C).")
    finally:
        elapsed = time.time() - start_time
        pipeline.stop()
        cv2.destroyAllWindows()

    # --- Write metadata sidecar ---
    metadata = {
        "session_id": session_id,
        "tree_id": args.tree_id,
        "sensor": "D455f",
        "serial_number": serial,
        "timestamp": timestamp,
        "resolution": [args.width, args.height],
        "requested_fps": args.fps,
        "elapsed_seconds": round(elapsed, 2),
        "frame_count_estimate": frame_count,
        "locked_exposure": locked_exposure,
        "locked_white_balance": locked_wb,
        "notes": args.notes,
        "recording_file": str(bag_path.name),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done. {frame_count} frames in {elapsed:.1f}s.")
    print(f"Saved: {bag_path}")
    print(f"Saved: {meta_path}")


if __name__ == "__main__":
    main()
