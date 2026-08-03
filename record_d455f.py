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
                        "clipping is above target (e.g. 0.85 = reduce by 15% per step); "
                        "inverse is used to increase exposure when too dark")
    p.add_argument("--target-clip-pct", type=float, default=3.0,
                   help="Stop reducing exposure once clipped-pixel percentage is at or "
                        "below this value")
    p.add_argument("--min-mean-brightness", type=float, default=60.0,
                   help="If mean image brightness (0-255) falls below this, increase "
                        "exposure -- prevents the calibration loop from only ever pushing "
                        "exposure down and ending up too dark in low light")
    p.add_argument("--settle-frames", type=int, default=5,
                   help="Frames to wait after changing exposure before measuring -- the "
                        "sensor needs a few frames for a new exposure setting to actually "
                        "take effect; measuring too soon reacts to stale data.")
    p.add_argument("--clip-threshold", type=int, default=250,
                   help="Pixel value (0-255) above which a channel counts as clipped")
    p.add_argument("--max-exposure-iterations", type=int, default=20,
                   help="Max calibration steps before giving up and using best found")
    p.add_argument("--notes", default="",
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

    # --- Warm-up: let real auto-exposure find a sane starting point ---
    # (auto-exposure's own convergence is a much better starting guess than
    # any fixed value, across varying lighting -- keep this part.)
    print(
        f"Starting warm-up ({args.warmup_frames} frames) to let auto-exposure settle...")
    profile = pipeline.start(config)
    color_sensor = profile.get_device().first_color_sensor()
    depth_sensor = profile.get_device().first_depth_sensor()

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
                cv2.imshow("D455f capture", img)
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

    # --- Unified calibration: handles BOTH overexposure (clipping) and
    # underexposure (low mean brightness) in one consistent loop, with a
    # settle period every iteration so measurements reflect the exposure
    # value actually being measured, not a stale prior frame. ---
    print(f"Auto-exposure converged to {locked_exposure:.1f}. Refining "
          f"(target: <={args.target_clip_pct}% clipped, >={args.min_mean_brightness} mean brightness)...")
    for iteration in range(args.max_exposure_iterations):
        color_sensor.set_option(rs.option.exposure, locked_exposure)
        # Let the new exposure setting actually take effect before measuring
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
                cv2.imshow("D455f capture", preview_img)
                cv2.waitKey(1)

        too_bright = clipped_pct > args.target_clip_pct
        too_dark = mean_brightness < args.min_mean_brightness

        if not too_bright and not too_dark:
            print(f"  Converged: clipping and brightness both within target.")
            break

        if too_bright:
            if locked_exposure <= min_exposure:
                print(f"  WARNING: hit minimum exposure ({min_exposure}) but still clipping "
                      f"{clipped_pct:.1f}%. Scene may be too bright even at minimum exposure "
                      f"-- consider shooting in shade.")
                break
            locked_exposure = max(
                locked_exposure * args.exposure_step, min_exposure)
        elif too_dark:
            if locked_exposure >= max_exposure:
                print(f"  WARNING: hit maximum exposure ({max_exposure}) but still too dark "
                      f"({mean_brightness:.1f} mean). Scene may be too dark even at maximum "
                      f"exposure -- consider additional lighting or a longer exposure isn't "
                      f"possible on this sensor.")
                break
            locked_exposure = min(
                locked_exposure / args.exposure_step, max_exposure)
    else:
        print(f"  Reached max iterations ({args.max_exposure_iterations}) without full "
              f"convergence -- using best exposure found.")

    color_sensor.set_option(rs.option.exposure, locked_exposure)
    print(f"Locked color exposure at {locked_exposure:.1f}"
          + (f", white balance at {locked_wb}" if locked_wb is not None else ""))

    pipeline.stop()

    # --- Restart pipeline, this time recording to .bag ---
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
