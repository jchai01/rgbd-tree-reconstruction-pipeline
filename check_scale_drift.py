#!/usr/bin/env python3
"""
Diagnostic: does the scale factor drift along the trajectory?

Computes the depth-vs-COLMAP scale ratio separately for each window of
consecutive frames, instead of one global value across the whole
sequence. If scale drifts (a known risk for monocular SfM over long/
complex paths), this shows up directly as a trend across windows.

Uses the same core logic as 03_recover_scale.py's ratio computation, just
windowed instead of global. No new capture needed -- runs on your
existing sparse model + depth data.

Usage:
    python check_scale_drift.py dataset/T05_d455f/sparse/0 dataset/T05_d455f --window-size 15
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pycolmap


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("sparse_model_dir")
    p.add_argument("dataset_dir")
    p.add_argument("--window-size", type=int, default=15,
                   help="Number of consecutive frames per window")
    p.add_argument("--max-depth-m", type=float, default=2.5)
    p.add_argument("--min-depth-m", type=float, default=0.2)
    return p.parse_args()


def _resolve(attr):
    return attr() if callable(attr) else attr


def get_extrinsics(image):
    cam_from_world = _resolve(image.cam_from_world)
    rotation = _resolve(cam_from_world.rotation)
    translation = _resolve(cam_from_world.translation)
    if hasattr(rotation, "matrix"):
        R = np.array(_resolve(rotation.matrix))
    else:
        R = np.array(rotation)
    t = np.array(translation)
    return R, t


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    depth_dir = dataset_dir / "depth"

    import json
    with open(dataset_dir / "intrinsics.json") as f:
        intr = json.load(f)
    depth_scale = intr["depth_scale_m_per_unit"]

    reconstruction = pycolmap.Reconstruction(args.sparse_model_dir)

    per_image_ratios = {}
    frame_indices = {}
    for image_id, image in reconstruction.images.items():
        try:
            frame_idx = int(Path(image.name).stem.split("_")[-1])
        except ValueError:
            continue
        frame_indices[image.name] = frame_idx

        depth_path = depth_dir / (Path(image.name).stem + ".png")
        if not depth_path.exists():
            continue
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth_m = depth_raw.astype(np.float32) * depth_scale

        R, t = get_extrinsics(image)
        ratios = []
        for point2D in image.points2D:
            if not point2D.has_point3D():
                continue
            point3D = reconstruction.points3D[point2D.point3D_id]
            xyz_world = np.array(
                [point3D.xyz[0], point3D.xyz[1], point3D.xyz[2]])
            xyz_cam = R @ xyz_world + t
            colmap_depth = xyz_cam[2]
            if colmap_depth <= 0:
                continue
            u, v = int(round(point2D.xy[0])), int(round(point2D.xy[1]))
            if not (0 <= v < depth_m.shape[0] and 0 <= u < depth_m.shape[1]):
                continue
            sensor_depth = depth_m[v, u]
            if sensor_depth < args.min_depth_m or sensor_depth > args.max_depth_m:
                continue
            ratios.append(sensor_depth / colmap_depth)

        if ratios:
            per_image_ratios[image.name] = ratios

    if not per_image_ratios:
        raise RuntimeError(
            "No valid ratios found -- check depth files match image names.")

    max_frame = max(frame_indices.values())
    print(f"Frame indices range: 0 to {max_frame}")
    print(
        f"\n{'Window':<15} {'N images':<10} {'N obs':<8} {'Scale (median)':<16} {'MAD'}")
    print("-" * 65)

    window_results = []
    for w_start in range(0, max_frame + 1, args.window_size):
        w_end = w_start + args.window_size - 1
        window_ratios = []
        n_images = 0
        for name, idx in frame_indices.items():
            if w_start <= idx <= w_end and name in per_image_ratios:
                window_ratios.extend(per_image_ratios[name])
                n_images += 1
        if len(window_ratios) < 10:
            continue
        window_ratios = np.array(window_ratios)
        scale = float(np.median(window_ratios))
        mad = float(np.median(np.abs(window_ratios - scale)))
        window_results.append((w_start, w_end, scale))
        print(f"{w_start:4d}-{w_end:<9d} {n_images:<10d} {len(window_ratios):<8d} "
              f"{scale:<16.4f} {mad:.4f}")

    scales = np.array([s for _, _, s in window_results])
    if len(scales) >= 3:
        drift_range = scales.max() - scales.min()
        drift_pct = 100 * drift_range / scales.mean()
        print(f"\nScale range across windows: {scales.min():.4f} to {scales.max():.4f} "
              f"({drift_pct:.1f}% spread)")
        if drift_pct > 20:
            print(">> SIGNIFICANT DRIFT detected -- scale is not consistent along the "
                  "trajectory. A single global scale factor is unreliable here; consider "
                  "using --scale-frame-min/--scale-frame-max in 03_recover_scale.py to "
                  "restrict to the window closest to your breast-height measurement, "
                  "using this table to pick the right range.")
        else:
            print(">> Scale looks reasonably consistent across windows -- drift is "
                  "probably not the main issue for this capture.")
    else:
        print("\nNot enough windows with sufficient data to assess drift.")


if __name__ == "__main__":
    main()
