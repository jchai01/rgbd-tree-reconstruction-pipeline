#!/usr/bin/env python3
"""
OAK-D Pro capture script for tree DBH data collection.

Uses DepthAI (not pyrealsense2 -- different SDK entirely, since OAK-D Pro
is a Luxonis device). Unlike the D455f/L515 scripts, this writes
synchronized RGB+depth frame PAIRS DIRECTLY during capture, rather than
recording to a single container file for later extraction -- DepthAI
doesn't have as clean a single-file recording abstraction as librealsense's
.bag/.db3, so this combines Stage 1 (extract) into the capture step itself.

Output layout matches exactly what 02_run_colmap_sfm.py onward expects:
    <output-dir>/rgb/frame_00000.png, frame_00001.png, ...
    <output-dir>/depth/frame_00000.png, frame_00001.png, ...
    <output-dir>/intrinsics.json
    <output-dir>/<session_id>.json  (capture metadata)

Because of this, there is NO separate "01_extract_frames.py" step for
OAK-D -- point 02_run_colmap_sfm.py directly at this script's --output-dir.

Same unified exposure calibration approach as the fixed D455f/L515
scripts: auto-exposure first for a sane starting point, then a closed
refinement loop checking BOTH clipping and mean brightness, with settle
frames between adjustments.

IMPORTANT -- exposure/ISO range: the --min-exposure-us/--max-exposure-us
and --min-iso/--max-iso defaults below are conservative common values for
OAK-D Pro's color sensor, NOT queried from the device (DepthAI doesn't
expose a simple queryable range the way pyrealsense2 does). Sanity-check
these against your specific unit if calibration behaves oddly -- run this
on the foam roller first, same as the other two sensors.

Depth is assumed to be in millimeters (uint16), matching RealSense's
convention -- verify this on your first capture with check_depth_frame.py
before trusting it across a full field session.

Usage:
    python record_oakd.py --tree-id T01 --output-dir dataset/T01_oakd --notes "shade, oak"
"""

import argparse
import json
import time
import datetime
from pathlib import Path

import numpy as np
import cv2
import depthai as dai


def parse_args():
    p = argparse.ArgumentParser(description="OAK-D Pro tree capture")
    p.add_argument("--tree-id", required=True)
    p.add_argument("--output-dir", default="./dataset")
    p.add_argument("--duration", type=float, default=None,
                   help="Recording length in seconds. If omitted, stop with Ctrl+C.")
    p.add_argument("--rgb-width", type=int, default=1280)
    p.add_argument("--rgb-height", type=int, default=720)
    p.add_argument("--mono-resolution", default="720p", choices=["400p", "720p", "800p"],
                   help="Resolution for stereo depth compute AND the actual saved depth "
                        "data -- this affects real captured quality, not just preview. "
                        "Use --preview-scale to keep the live display cheap without "
                        "sacrificing this.")
    p.add_argument("--subpixel", action="store_true", default=True,
                   help="Subpixel disparity for smoother/more precise depth. On by "
                        "default -- its compute cost turned out modest in practice.")
    p.add_argument("--no-subpixel", dest="subpixel", action="store_false")
    p.add_argument("--preview-scale", type=float, default=0.3,
                   help="Downscale factor applied ONLY to the live preview display "
                        "(both RGB and depth panels), before the expensive per-pixel "
                        "colorization/normalization steps. Does NOT affect saved "
                        "frames or actual capture resolution -- purely cuts host-side "
                        "rendering cost. E.g. 0.3 on a 1280x720 stream previews at "
                        "roughly 384x216 while still capturing/saving full resolution.")
    p.add_argument("--minimal-preview", action="store_true", default=False,
                   help="During recording, show RGB only -- no depth colorization, "
                        "no depth panel, no coverage calc/warning. Trades away the "
                        "live occlusion/coverage feedback for the cheapest possible "
                        "preview. Real captured depth data is completely unaffected "
                        "either way -- this only changes what you see live.")
    p.add_argument("--confidence-threshold", type=int, default=200,
                   help="StereoDepth confidence threshold (0-255, lower = stricter/"
                        "more conservative depth, rejects more low-confidence pixels). "
                        "DepthAI's own default (~245) is fairly permissive; 200 is a "
                        "moderately more conservative starting point.")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--interval", type=float, default=0.5,
                   help="Seconds between saved frames (matches the D455f/L515 extraction "
                        "--interval -- controls overlap for COLMAP)")
    # Note: no --blur-thresh here -- all candidate frames are saved during
    # capture, and blur filtering happens afterward via
    # prune_blurry_frames.py, so a miscalibrated threshold never costs a
    # recapture (sharpness scores are still logged per frame either way).

    p.add_argument("--warmup-frames", type=int, default=30)
    p.add_argument("--exposure-step", type=float, default=0.85)
    p.add_argument("--target-clip-pct", type=float, default=3.0)
    p.add_argument("--min-mean-brightness", type=float, default=60.0)
    p.add_argument("--settle-frames", type=int, default=5)
    p.add_argument("--clip-threshold", type=int, default=250)
    p.add_argument("--max-exposure-iterations", type=int, default=20)
    p.add_argument("--min-exposure-us", type=int, default=1000,
                   help="[approximate -- verify against your unit] minimum exposure time")
    p.add_argument("--max-exposure-us", type=int, default=33000,
                   help="[approximate] maximum exposure time for ~30fps")
    p.add_argument("--iso", type=int, default=400,
                   help="Fixed ISO/sensitivity used throughout calibration and capture "
                        "(kept constant; only exposure time is adjusted, to avoid "
                        "conflating two noise sources)")

    p.add_argument("--notes", default="")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--preview-every-n", type=int, default=3,
                   help="Only render the preview window every Nth frame, to reduce "
                        "host-side rendering lag (cv2.normalize/colorMap/imshow adds "
                        "up per-frame in plain Python). Frame capture/saving still "
                        "happens at full rate underneath -- this only affects how "
                        "often the display updates. Set to 1 to render every frame.")
    return p.parse_args()


MONO_RES_MAP = {
    "400p": dai.MonoCameraProperties.SensorResolution.THE_400_P,
    "720p": dai.MonoCameraProperties.SensorResolution.THE_720_P,
    "800p": dai.MonoCameraProperties.SensorResolution.THE_800_P,
}


def build_pipeline(args):
    pipeline = dai.Pipeline()

    cam_rgb = pipeline.create(dai.node.ColorCamera)
    cam_rgb.setResolution(
        dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    # CONFIRMED tonight (two independent tests): setVideoSize() center-crops
    # the sensor to hit the requested pixel size, rather than scaling the
    # full FOV down -- that's what was causing the "zoomed in" view. Using
    # setIspScale() instead preserves the full sensor FOV while still
    # reducing resolution. 2/3 of the 1080p sensor = 1280x720 output.
    # Adjust the fraction if you need a different target size, but keep it
    # as a reduced fraction (e.g. 1/2, 2/3) rather than switching back to
    # an arbitrary pixel target via setVideoSize.
    cam_rgb.setIspScale(2, 3)
    ACTUAL_VIDEO_WIDTH = 1920 * 2 // 3   # 1280 -- fixed by the scale above,
    # 720     not directly by args.rgb_width/height
    ACTUAL_VIDEO_HEIGHT = 1080 * 2 // 3
    # Small, separate preview stream purely for cheap live display -- arrives
    # already small at the source, no resize needed. Decoupled entirely from
    # the saved .video stream, same principle as mono-resolution vs
    # preview-scale: real captured quality and live-display cost are two
    # independent knobs now.
    preview_w = max(64, int(ACTUAL_VIDEO_WIDTH * args.preview_scale))
    preview_h = max(36, int(ACTUAL_VIDEO_HEIGHT * args.preview_scale))
    cam_rgb.setPreviewSize(preview_w, preview_h)
    cam_rgb.setInterleaved(False)
    cam_rgb.setFps(args.fps)

    mono_left = pipeline.create(dai.node.MonoCamera)
    mono_right = pipeline.create(dai.node.MonoCamera)
    mono_left.setResolution(MONO_RES_MAP[args.mono_resolution])
    mono_right.setResolution(MONO_RES_MAP[args.mono_resolution])
    mono_left.setBoardSocket(dai.CameraBoardSocket.LEFT)
    mono_right.setBoardSocket(dai.CameraBoardSocket.RIGHT)
    mono_left.setFps(args.fps)
    mono_right.setFps(args.fps)

    stereo = pipeline.create(dai.node.StereoDepth)

    preset_candidates = ["DEFAULT", "HIGH_ACCURACY",
                         "HIGH_DETAIL", "FAST_ACCURACY", "FAST_DENSITY"]
    preset_applied = None
    for name in preset_candidates:
        if hasattr(dai.node.StereoDepth.PresetMode, name):
            stereo.setDefaultProfilePreset(
                getattr(dai.node.StereoDepth.PresetMode, name))
            preset_applied = name
            break
    print(
        f"StereoDepth preset: {preset_applied or 'none available -- using explicit settings only'}")

    stereo.setLeftRightCheck(True)   # removes many false-positive depth
    # matches at occlusion boundaries
    # Subpixel is OFF by default now -- it's a real, meaningful compute cost
    # on the VPU (not just host-side rendering), and was likely a genuine
    # contributor to the lag, not just the heavier .video stream. This
    # trades some depth precision for responsiveness. Re-enable with
    # --subpixel once capture feels responsive and precision matters more
    # than field usability (e.g. for your final validated tree captures).
    stereo.setSubpixel(args.subpixel)
    stereo.initialConfig.setConfidenceThreshold(args.confidence_threshold)
    # align depth to RGB, matching
    stereo.setDepthAlign(dai.CameraBoardSocket.RGB)
    # the D455f/L515 pipeline's assumption
    mono_left.out.link(stereo.left)
    mono_right.out.link(stereo.right)

    sync = pipeline.create(dai.node.Sync)
    cam_rgb.video.link(sync.inputs["rgb"])  # full-quality stream, synced with
    # depth, saved to disk
    stereo.depth.link(sync.inputs["depth"])

    # DepthAI v3: XLinkOut/XLinkIn nodes were removed. Queues are created
    # directly from a node's output/input ports instead.
    synced_queue = sync.out.createOutputQueue()
    control_queue = cam_rgb.inputControl.createInputQueue()

    # Separate, small, UNSYNCED preview queue -- purely for cheap live
    # display, arrives already small (no resize needed), and is polled
    # non-blockingly (tryGet) in the main loop so display timing never
    # holds up the actual capture/save loop.
    preview_queue = cam_rgb.preview.createOutputQueue()

    return pipeline, cam_rgb, synced_queue, control_queue, preview_queue


def get_rgbd_frame(synced_queue, timeout_ms=1000):
    msg_group = synced_queue.get()
    rgb_msg = msg_group["rgb"]
    rgb_frame = rgb_msg.getCvFrame()
    depth_frame = msg_group["depth"].getFrame()  # uint16, assumed mm
    return rgb_frame, depth_frame, rgb_msg


def get_preview_frame(preview_queue):
    """Non-blocking -- returns None if no new preview frame is ready yet,
    rather than waiting. Never holds up the main capture loop."""
    msg = preview_queue.tryGet()
    return msg.getCvFrame() if msg is not None else None


def make_rgb_only_preview(color_img, status_text, status_color, preview_scale=1.0):
    """Lightweight preview for warm-up/exposure calibration -- no depth
    colorization at all, since checking exposure only needs the RGB image.
    Much cheaper than the full make_preview() used during actual recording."""
    if preview_scale != 1.0:
        color_img = cv2.resize(
            color_img, None, fx=preview_scale, fy=preview_scale)
    cv2.putText(color_img, status_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(color_img, "press 'q' to stop", (10, color_img.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return color_img


def make_preview(color_img, depth_img, frame_count, recording, elapsed, status_extra="",
                 coverage_history=None, preview_scale=1.0):
    # Coverage % is computed on the FULL-RESOLUTION depth data, before any
    # preview downscaling -- this is a real data-quality signal, not just
    # a display concern, so it shouldn't be affected by preview size.
    coverage_pct = None
    if recording:
        h, w = depth_img.shape
        center_region = depth_img[h//4:3*h//4, w//4:3*w//4]
        coverage_pct = 100 * np.sum(center_region > 0) / center_region.size

    # If color_img still needs scaling down (e.g. a full-size frame was
    # passed directly rather than the small preview-queue stream), do that
    # first.
    if preview_scale != 1.0:
        color_small = cv2.resize(
            color_img, None, fx=preview_scale, fy=preview_scale)
    else:
        color_small = color_img

    # ALWAYS resize depth to match color_small's actual size before
    # colorization, regardless of how color_small got to its current size --
    # this is what actually saves compute. Colorizing at full resolution
    # then shrinking afterward would defeat the point entirely.
    target_h, target_w = color_small.shape[:2]
    depth_small = cv2.resize(
        depth_img, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    depth_vis = cv2.normalize(depth_small, None, 0,
                              255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    if depth_vis.shape[0] != color_small.shape[0]:
        scale = color_small.shape[0] / depth_vis.shape[0]
        depth_vis = cv2.resize(
            depth_vis, (int(depth_vis.shape[1] * scale), color_small.shape[0]))
    combined = np.hstack((color_small, depth_vis))

    status = f"REC  {elapsed:5.1f}s  frames:{frame_count}" if recording else f"WARM-UP {status_extra}"
    color = (0, 0, 255) if recording else (0, 200, 200)
    cv2.putText(combined, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(combined, "press 'q' to stop", (10, combined.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    if recording:
        cov_color = (0, 255, 0) if coverage_pct > 50 else (
            0, 165, 255) if coverage_pct > 25 else (0, 0, 255)
        cv2.putText(combined, f"depth coverage: {coverage_pct:.0f}%", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, cov_color, 2)

        if coverage_history is not None:
            coverage_history.append(coverage_pct)
            if len(coverage_history) > 30:
                coverage_history.pop(0)
            recent_avg = np.mean(coverage_history)
            if len(coverage_history) >= 15 and recent_avg < 30:
                cv2.putText(combined, "LOW COVERAGE -- consider re-walking this arc",
                            (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return combined


def sharpness_score(gray_img):
    return cv2.Laplacian(gray_img, cv2.CV_64F).var()


def main():
    args = parse_args()

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"{args.tree_id}_oakd_{timestamp}"
    out_dir = Path(args.output_dir)
    rgb_dir = out_dir / "rgb"
    depth_dir = out_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    # --- Camera intrinsics, needed for downstream stages ---
    # NOTE: DepthAI v3's pipeline.start()/isRunning() pattern (used below)
    # doesn't keep a persistent `device` object around the way the old
    # `with dai.Device(pipeline) as device:` pattern did. Calibration is
    # read via a short-lived standalone connection first, then closed
    # before starting the main pipeline. This is the part of the v3 port
    # I'm least certain about -- if THIS specific call errors, paste the
    # exact traceback and I'll adjust it rather than guess further.
    temp_device = dai.Device()
    print(f"Connected: {temp_device.getDeviceName()}")
    try:
        usb_speed = temp_device.getUsbSpeed()
        print(f"USB speed: {usb_speed}")
        if "HIGH" in str(usb_speed).upper() or "2" in str(usb_speed):
            print("WARNING: this looks like a USB2 connection, not USB3. If lag "
                  "persists even after all preview/render optimizations, THIS is "
                  "likely the real bottleneck -- USB2 bandwidth is a hard limit no "
                  "amount of host-side code changes can work around. Try a "
                  "different cable/port (USB3-rated, blue connector) or a shorter "
                  "cable if using an extension.")
    except AttributeError:
        pass  # getUsbSpeed() not available on this DepthAI version, skip silently
    calib = temp_device.readCalibration()

    # setIspScale(2,3) on the 1080p sensor fixes video output to 1280x720,
    # independent of --rgb-width/--rgb-height (see build_pipeline) -- use
    # that actual value for intrinsics, not the args.
    actual_width = 1920 * 2 // 3
    actual_height = 1080 * 2 // 3
    if (actual_width, actual_height) != (args.rgb_width, args.rgb_height):
        print(f"NOTE: actual video output is {actual_width}x{actual_height} "
              f"(from ISP scale), not --rgb-width/--rgb-height "
              f"({args.rgb_width}x{args.rgb_height}). Using the actual value.")

    intrinsics_matrix = calib.getCameraIntrinsics(
        dai.CameraBoardSocket.RGB, actual_width, actual_height
    )
    fx, fy = intrinsics_matrix[0][0], intrinsics_matrix[1][1]
    cx, cy = intrinsics_matrix[0][2], intrinsics_matrix[1][2]
    temp_device.close()

    intrinsics = {
        "width": actual_width,
        "height": actual_height,
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "depth_scale_m_per_unit": 0.001,  # assumed mm -- VERIFY on first capture
    }
    with open(out_dir / "intrinsics.json", "w") as f:
        json.dump(intrinsics, f, indent=2)
    print(f"Intrinsics: fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")

    pipeline, cam_rgb, synced_queue, control_queue, preview_queue = build_pipeline(
        args)

    pipeline.start()
    with pipeline:
        print("Pipeline started.")

        # --- Warm-up: let auto-exposure find a starting point ---
        print(f"Warm-up ({args.warmup_frames} frames)...")
        last_rgb_msg = None
        for i in range(args.warmup_frames):
            rgb, depth, rgb_msg = get_rgbd_frame(synced_queue)
            last_rgb_msg = rgb_msg
            if not args.no_preview:
                preview_frame = get_preview_frame(preview_queue)
                if preview_frame is not None:
                    img = make_rgb_only_preview(
                        preview_frame, "WARM-UP", (0, 200, 200))
                    cv2.imshow("OAK-D capture", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Aborted during warm-up.")
                    cv2.destroyAllWindows()
                    return

        # --- Unified exposure calibration (same approach as D455f/L515) ---
        # Starting point: read back what the camera's OWN auto-exposure
        # actually converged to during warm-up (via frame metadata), rather
        # than a scene-blind arithmetic guess. This mirrors the D455f/L515
        # scripts' approach and fixes a real bug where the previous version
        # used a fixed (min+max)/4 formula that ignored the scene entirely --
        # confirmed by it "converging" on iteration 1 without ever adjusting.
        try:
            locked_exposure = last_rgb_msg.getExposureTime().total_seconds() * 1_000_000
            locked_exposure = int(locked_exposure)
            print(
                f"Auto-exposure converged to {locked_exposure}us during warm-up.")
        except AttributeError:
            # Fallback if getExposureTime() isn't available on this DepthAI
            # version -- paste the exact error here if this triggers, so the
            # correct metadata accessor can be confirmed for your version.
            locked_exposure = (args.min_exposure_us +
                               args.max_exposure_us) // 4
            print(f"WARNING: could not read back real auto-exposure value "
                  f"(getExposureTime() unavailable) -- falling back to a fixed "
                  f"starting guess ({locked_exposure}us). This means calibration "
                  f"is less informed by actual scene lighting.")
        locked_exposure = max(args.min_exposure_us, min(
            locked_exposure, args.max_exposure_us))

        print(f"Calibrating exposure (target: <={args.target_clip_pct}% clipped, "
              f">={args.min_mean_brightness} mean brightness)...")
        for iteration in range(args.max_exposure_iterations):
            ctrl = dai.CameraControl()
            ctrl.setManualExposure(locked_exposure, args.iso)
            control_queue.send(ctrl)

            for _ in range(args.settle_frames):
                rgb, depth, _ = get_rgbd_frame(synced_queue)

            # Calibrate against a central region, not the full frame --
            # outdoors, a bright sky or background can average out to look
            # "fine" in full-frame stats while the actual subject (trunk)
            # is badly over/underexposed.
            h, w = rgb.shape[:2]
            roi = rgb[h//4:3*h//4, w//4:3*w//4]
            clipped_pct = 100 * \
                np.sum(np.any(roi >= args.clip_threshold, axis=2)) / \
                (roi.shape[0] * roi.shape[1])
            mean_brightness = float(roi.mean())
            print(f"  iteration {iteration+1}: exposure={locked_exposure}us, "
                  f"clipped={clipped_pct:.1f}%, mean_brightness={mean_brightness:.1f}")

            if not args.no_preview:
                preview_frame = get_preview_frame(preview_queue)
                if preview_frame is not None:
                    status_text = f"CALIBRATING clip={clipped_pct:.1f}% bright={mean_brightness:.0f}"
                    img = make_rgb_only_preview(
                        preview_frame, status_text, (0, 200, 200))
                    cv2.imshow("OAK-D capture", img)
                cv2.waitKey(1)

            too_bright = clipped_pct > args.target_clip_pct
            too_dark = mean_brightness < args.min_mean_brightness

            if not too_bright and not too_dark:
                print("  Converged.")
                break
            if too_bright:
                if locked_exposure <= args.min_exposure_us:
                    print("  WARNING: hit minimum exposure but still clipping.")
                    break
                locked_exposure = max(
                    int(locked_exposure * args.exposure_step), args.min_exposure_us)
            elif too_dark:
                if locked_exposure >= args.max_exposure_us:
                    print("  WARNING: hit maximum exposure but still too dark.")
                    break
                locked_exposure = min(
                    int(locked_exposure / args.exposure_step), args.max_exposure_us)
        else:
            print(
                f"  Reached max iterations -- using best exposure found ({locked_exposure}us).")

        ctrl = dai.CameraControl()
        ctrl.setManualExposure(locked_exposure, args.iso)
        control_queue.send(ctrl)
        print(f"Locked exposure at {locked_exposure}us, ISO {args.iso}")

        # --- Capture loop: save frame pairs at --interval, with blur rejection ---
        print("Walk the loop now. Press Ctrl+C or 'q' to stop."
              if args.duration is None else f"Recording for {args.duration}s.")
        log_rows = []
        last_saved_t = None
        saved_count = 0
        frame_idx = 0
        start_time = time.time()
        coverage_history = []

        try:
            while pipeline.isRunning():
                rgb, depth, _ = get_rgbd_frame(synced_queue)
                elapsed = time.time() - start_time
                frame_idx += 1

                if not args.no_preview and frame_idx % args.preview_every_n == 0:
                    preview_frame = get_preview_frame(preview_queue)
                    if preview_frame is not None:
                        if args.minimal_preview:
                            status_text = f"REC {elapsed:5.1f}s frames:{saved_count}"
                            img = make_rgb_only_preview(
                                preview_frame, status_text, (0, 0, 255))
                        else:
                            img = make_preview(preview_frame, depth, saved_count, True, elapsed,
                                               coverage_history=coverage_history)
                        cv2.imshow("OAK-D capture", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\nStopped by user (q).")
                        break

                if last_saved_t is not None and (elapsed - last_saved_t) < args.interval:
                    if args.duration is not None and elapsed >= args.duration:
                        break
                    continue

                gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
                score = sharpness_score(gray)
                # NOTE: frames are saved regardless of sharpness score --
                # blur filtering happens as a separate post-capture step
                # (see prune_blurry_frames.py) instead of live, since a
                # miscalibrated --blur-thresh here would otherwise discard
                # the actual pixel data permanently, costing a full
                # recapture (this bit us once already: OAK-D's sharpness
                # score scale differs from the D455f-calibrated default).
                log_rows.append({"frame_idx": frame_idx, "elapsed_s": elapsed,
                                 "sharpness": score, "kept": True})

                name = f"frame_{saved_count:05d}"
                cv2.imwrite(str(rgb_dir / f"{name}.png"), rgb)
                cv2.imwrite(
                    str(depth_dir / f"{name}.png"), depth.astype(np.uint16))
                saved_count += 1
                last_saved_t = elapsed

                if args.duration is not None and elapsed >= args.duration:
                    break
        except KeyboardInterrupt:
            print("\nStopped by user (Ctrl+C).")
        finally:
            elapsed = time.time() - start_time
            cv2.destroyAllWindows()

    import csv
    with open(out_dir / "extraction_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame_idx", "elapsed_s", "sharpness", "kept"])
        writer.writeheader()
        writer.writerows(log_rows)

    metadata = {
        "session_id": session_id,
        "tree_id": args.tree_id,
        "sensor": "OAK-D Pro",
        "timestamp": timestamp,
        "resolution": [actual_width, actual_height],
        "requested_fps": args.fps,
        "elapsed_seconds": round(elapsed, 2),
        "frame_count_saved": saved_count,
        "locked_exposure_us": locked_exposure,
        "iso": args.iso,
        "notes": args.notes,
    }
    with open(out_dir / f"{session_id}.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Done. Saved {saved_count} frame pairs (from {len(log_rows)} candidates).")
    print(f"RGB: {rgb_dir}")
    print(f"Depth: {depth_dir}")
    print(f"Intrinsics: {out_dir / 'intrinsics.json'}")
    print(f"\nNo separate extraction step needed -- run 02_run_colmap_sfm.py "
          f"directly on {out_dir}")


if __name__ == "__main__":
    main()
