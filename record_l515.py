#!/usr/bin/env python3
"""
L515 capture script for tree DBH data collection.

Adapted from record_d455f.py -- same exposure calibration, preview, and
.db3 recording approach, since these are sensor-agnostic within the
RealSense SDK. Key differences from the D455f version:

  - L515 is solid-state LiDAR (ToF), not active stereo -- depth and color
    streams commonly pair at different native resolutions than the D455f,
    so depth width/height are exposed separately here.
  - L515 has a laser power control (depth-sensor-specific) not present
    on D400-series cameras -- logged in metadata for reproducibility.
    Left at device default unless --laser-power is set explicitly.
  - L515 is known to be MORE sensitive to outdoor sunlight than the
    D455f's active stereo -- if you're capturing outdoors, prefer shade
    or overcast conditions specifically for this sensor.

IR/infrared stream is disabled to keep file size down.

IMPORTANT -- SDK VERSION: L515 support was dropped in librealsense/pyrealsense2
2.55.x and later. This script requires pyrealsense2==2.54.2 specifically,
installed in a SEPARATE environment from whatever version you're using for
the D455f (which needs a newer SDK for the .db3 recording format). Because
of this version difference, recordings here use the OLDER .bag format
(2.54.2 predates the .db3 change) -- this is expected, not a bug. Make sure
you also use the SAME 2.54.2 environment when running 01_extract_frames.py
on L515 .bag files later.

Usage:
    python record_l515.py --tree-id T01 --output-dir ./captures --notes "shade, oak"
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
    p = argparse.ArgumentParser(description="L515 tree capture")
    p.add_argument("--tree-id", required=True,
                   help="Tree identifier, e.g. T01")
    p.add_argument("--output-dir", default="./captures",
                   help="Where to save .db3 + metadata")
    p.add_argument("--duration", type=float, default=None,
                   help="Recording length in seconds. If omitted, stop with Ctrl+C.")
    p.add_argument("--width", type=int, default=1280,
                   help="Color stream width")
    p.add_argument("--height", type=int, default=720,
                   help="Color stream height")
    p.add_argument("--depth-width", type=int, default=640,
                   help="Depth stream width (L515 native depth res differs from color, "
                        "commonly 640x480 or 1024x768)")
    p.add_argument("--depth-height", type=int,
                   default=480, help="Depth stream height")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--warmup-frames", type=int, default=30,
                   help="Frames to let auto-exposure settle before locking it. L515 also "
                        "benefits from a longer idle period before capture for thermal "
                        "stability -- consider letting the device sit powered-on for a "
                        "minute or two before your first capture of a session.")
    p.add_argument("--exposure-step", type=float, default=0.85)
    p.add_argument("--target-clip-pct", type=float, default=3.0)
    p.add_argument("--min-mean-brightness", type=float, default=60.0,
                   help="If mean image brightness (0-255) falls below this, increase "
                        "exposure -- prevents ending up too dark in low light")
    p.add_argument("--settle-frames", type=int, default=5,
                   help="Frames to wait after changing exposure before measuring")
    p.add_argument("--clip-threshold", type=int, default=250)
    p.add_argument("--max-exposure-iterations", type=int, default=20)
    p.add_argument("--laser-power", type=float, default=None,
                   help="Override laser power (device-specific range, typically 0-100). "
                        "Left at device default if not set -- default is usually fine; "
                        "only override if you have a specific reason.")
    p.add_argument("--notes", default="",
                   help="Free-text notes, e.g. lighting/species")
    p.add_argument("--serial", default=None, help="Camera serial number, if you have "
                   "multiple RealSense devices connected")
    p.add_argument("--no-preview", action="store_true")
    return p.parse_args()


def make_preview(color_frame, depth_frame, colorizer, frame_count, recording, elapsed):
    color_img = np.asanyarray(color_frame.get_data())
    depth_img = np.asanyarray(colorizer.colorize(depth_frame).get_data())
    if depth_img.shape[0] != color_img.shape[0]:
        scale = color_img.shape[0] / depth_img.shape[0]
        depth_img = cv2.resize(
            depth_img, (int(depth_img.shape[1] * scale), color_img.shape[0]))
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
    name = dev.get_info(rs.camera_info.name)
    print(
        f"Using device: {name} (serial {dev.get_info(rs.camera_info.serial_number)})")
    if "L515" not in name:
        print(f"WARNING: connected device name doesn't contain 'L515' -- got '{name}'. "
              f"If you have multiple RealSense devices connected, pass --serial explicitly "
              f"to make sure you're recording from the L515.")
    return dev


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"{args.tree_id}_l515_{timestamp}"
    bag_path = out_dir / f"{session_id}.bag"
    meta_path = out_dir / f"{session_id}.json"

    device = find_device(args.serial)
    serial = device.get_info(rs.camera_info.serial_number)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, args.depth_width,
                         args.depth_height, rs.format.z16, args.fps)
    config.enable_stream(rs.stream.color, args.width,
                         args.height, rs.format.bgr8, args.fps)

    print(
        f"Starting warm-up ({args.warmup_frames} frames) to let auto-exposure settle...")
    profile = pipeline.start(config)
    color_sensor = profile.get_device().first_color_sensor()
    depth_sensor = profile.get_device().first_depth_sensor()

    laser_power_used = None
    if depth_sensor.supports(rs.option.laser_power):
        current_laser_power = depth_sensor.get_option(rs.option.laser_power)
        if args.laser_power is not None:
            depth_sensor.set_option(rs.option.laser_power, args.laser_power)
            laser_power_used = args.laser_power
            print(f"Laser power overridden to {args.laser_power}")
        else:
            laser_power_used = current_laser_power
            print(f"Laser power at device default: {current_laser_power}")

    colorizer = rs.colorizer()
    warmup_start = time.time()
    for i in range(args.warmup_frames):
        frames = pipeline.wait_for_frames()
        if not args.no_preview:
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame and depth_frame:
                img = make_preview(
                    color_frame, depth_frame, colorizer, i, False, time.time() - warmup_start)
                cv2.imshow("L515 capture", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Aborted during warm-up.")
                    pipeline.stop()
                    cv2.destroyAllWindows()
                    return

    locked_exposure = color_sensor.get_option(rs.option.exposure)
    locked_wb = color_sensor.get_option(
        rs.option.white_balance) if color_sensor.supports(rs.option.white_balance) else None

    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    if color_sensor.supports(rs.option.enable_auto_white_balance):
        color_sensor.set_option(rs.option.enable_auto_white_balance, 0)
        if locked_wb is not None:
            color_sensor.set_option(rs.option.white_balance, locked_wb)

    exposure_range = color_sensor.get_option_range(rs.option.exposure)
    min_exposure = max(exposure_range.min, 1)
    max_exposure = exposure_range.max

    print(f"Auto-exposure converged to {locked_exposure:.1f}. Refining "
          f"(target: <={args.target_clip_pct}% clipped, >={args.min_mean_brightness} mean brightness)...")
    for iteration in range(args.max_exposure_iterations):
        color_sensor.set_option(rs.option.exposure, locked_exposure)
        for _ in range(args.settle_frames):
            frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        img = np.asanyarray(color_frame.get_data())
        clipped_pct = 100 * \
            np.sum(np.any(img >= args.clip_threshold, axis=2)) / \
            (img.shape[0] * img.shape[1])
        mean_brightness = float(img.mean())
        print(f"  iteration {iteration+1}: exposure={locked_exposure:.1f}, "
              f"clipped={clipped_pct:.1f}%, mean_brightness={mean_brightness:.1f}")

        if not args.no_preview:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                preview_img = make_preview(
                    color_frame, depth_frame, colorizer, iteration, False, 0)
                cv2.imshow("L515 capture", preview_img)
                cv2.waitKey(1)

        too_bright = clipped_pct > args.target_clip_pct
        too_dark = mean_brightness < args.min_mean_brightness

        if not too_bright and not too_dark:
            print(f"  Converged: clipping and brightness both within target.")
            break

        if too_bright:
            if locked_exposure <= min_exposure:
                print(f"  WARNING: hit minimum exposure ({min_exposure}) but still clipping "
                      f"{clipped_pct:.1f}%.")
                break
            locked_exposure = max(
                locked_exposure * args.exposure_step, min_exposure)
        elif too_dark:
            if locked_exposure >= max_exposure:
                print(f"  WARNING: hit maximum exposure ({max_exposure}) but still too dark "
                      f"({mean_brightness:.1f} mean).")
                break
            locked_exposure = min(
                locked_exposure / args.exposure_step, max_exposure)
    else:
        print(f"  Reached max iterations ({args.max_exposure_iterations}) without hitting "
              f"target clipping -- using best exposure found.")

    color_sensor.set_option(rs.option.exposure, locked_exposure)
    print(f"Locked color exposure at {locked_exposure:.1f}"
          + (f", white balance at {locked_wb}" if locked_wb is not None else ""))

    pipeline.stop()

    config.enable_record_to_file(str(bag_path))
    print(f"Recording to {bag_path}")
    print("Walk the loop now. Press Ctrl+C to stop." if args.duration is None
          else f"Recording for {args.duration} seconds.")

    pipeline.start(config)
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
                    cv2.imshow("L515 capture", img)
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

    metadata = {
        "session_id": session_id,
        "tree_id": args.tree_id,
        "sensor": "L515",
        "serial_number": serial,
        "timestamp": timestamp,
        "color_resolution": [args.width, args.height],
        "depth_resolution": [args.depth_width, args.depth_height],
        "requested_fps": args.fps,
        "elapsed_seconds": round(elapsed, 2),
        "frame_count_estimate": frame_count,
        "locked_exposure": locked_exposure,
        "locked_white_balance": locked_wb,
        "laser_power": laser_power_used,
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
