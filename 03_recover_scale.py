#!/usr/bin/env python3
"""
Stage 3: Recover metric scale for the COLMAP sparse model using depth frames.

COLMAP's monocular reconstruction is correct up to an unknown scale factor.
For each sparse 3D point visible in an image, we compare:
  - its distance from that camera in COLMAP's (arbitrary) units
  - the actual depth value at that pixel, in meters, from the RealSense depth frame

The ratio of these two gives a per-point scale estimate. We take the
median across many points/images (robust to outliers/noisy depth) as the
global scale factor, then apply it to all camera positions and 3D points.

Outputs:
  - scale_factor.json (the recovered scale + diagnostics)
  - scaled_poses.json (camera poses in metric units, for stage 4)
  - scaled_points3D.ply (sparse cloud in metric units, for a quick sanity check)

Usage:
    python 03_recover_scale.py dataset/T01_d455f/sparse/0 dataset/T01_d455f
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap


def parse_args():
    p = argparse.ArgumentParser(
        description="Recover metric scale from depth frames")
    p.add_argument("sparse_model_dir",
                   help="Path to COLMAP sparse/0 (from stage 2)")
    p.add_argument("dataset_dir", help="Path to the stage-1 dataset dir "
                   "(contains depth/ and intrinsics.json)")
    p.add_argument("--max-depth-m", type=float, default=8.0,
                   help="Ignore depth readings beyond this range (sensor noise increases "
                        "a lot near max range)")
    p.add_argument("--min-depth-m", type=float, default=0.2,
                   help="Ignore depth readings closer than this (near-range noise/invalid zeros)")
    p.add_argument("--pose-mad-multiplier", type=float, default=6,
                   help="Reject camera poses whose position is beyond this many median "
                        "absolute deviations from the median camera position -- catches "
                        "badly-registered images (weak overlap -> wrong pose) before they "
                        "contaminate the fused point cloud.")
    return p.parse_args()


def quat_to_rotmat(qw, qx, qy, qz):
    return np.array([
        [1 - 2*qy**2 - 2*qz**2,     2*qx*qy - 2*qz*qw,       2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw,         1 - 2*qx**2 - 2*qz**2,   2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw,         2*qy*qz + 2 *
            qx*qw,       1 - 2*qx**2 - 2*qy**2],
    ])


def _resolve(attr):
    """Some pycolmap versions expose pose components as properties, others as
    bound methods. Call it if it's callable, otherwise use it directly."""
    return attr() if callable(attr) else attr


def get_extrinsics(image):
    """Return (R, t) as numpy arrays, robust to pycolmap API version differences."""
    cam_from_world = _resolve(image.cam_from_world)
    rotation = _resolve(cam_from_world.rotation)
    translation = _resolve(cam_from_world.translation)

    # `rotation` may itself be a Rotation3d object (needs .matrix()) or already
    # a raw matrix/array, depending on version.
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

    with open(dataset_dir / "intrinsics.json") as f:
        intr = json.load(f)
    depth_scale = intr["depth_scale_m_per_unit"]

    import cv2  # local import so stage 3 doesn't require cv2 unless run standalone

    reconstruction = pycolmap.Reconstruction(args.sparse_model_dir)

    ratios = []
    for image_id, image in reconstruction.images.items():
        depth_path = depth_dir / (Path(image.name).stem + ".png")
        if not depth_path.exists():
            continue
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth_m = depth_raw.astype(np.float32) * depth_scale

        # Camera extrinsics: world point -> camera frame via R, t (COLMAP convention)
        R, t = get_extrinsics(image)

        for point2D in image.points2D:
            if not point2D.has_point3D():
                continue
            point3D = reconstruction.points3D[point2D.point3D_id]
            xyz_world = np.array(
                [point3D.xyz[0], point3D.xyz[1], point3D.xyz[2]])
            xyz_cam = R @ xyz_world + t
            colmap_depth = xyz_cam[2]  # z-component = depth along camera axis
            if colmap_depth <= 0:
                continue

            u, v = int(round(point2D.xy[0])), int(round(point2D.xy[1]))
            if not (0 <= v < depth_m.shape[0] and 0 <= u < depth_m.shape[1]):
                continue
            sensor_depth = depth_m[v, u]
            if sensor_depth < args.min_depth_m or sensor_depth > args.max_depth_m:
                continue  # invalid/zero/out-of-range reading

            ratios.append(sensor_depth / colmap_depth)

    if len(ratios) < 20:
        raise RuntimeError(f"Only {len(ratios)} valid depth/COLMAP point pairs found -- "
                           f"too few for a reliable scale estimate. Check that depth "
                           f"frame filenames match RGB frame names, and that the "
                           f"reconstruction actually has enough triangulated points.")

    ratios = np.array(ratios)
    scale = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - scale)))  # robust spread estimate

    print(
        f"Recovered scale factor: {scale:.4f}  (from {len(ratios)} point observations)")
    print(f"Median absolute deviation: {mad:.4f} "
          f"({'looks consistent' if mad < 0.1 * scale else 'HIGH SPREAD -- inspect before trusting this'})")

    with open(dataset_dir / "scale_factor.json", "w") as f:
        json.dump({"scale": scale, "mad": mad,
                  "n_observations": len(ratios)}, f, indent=2)

    # Compute all camera centers first, so we can detect badly-registered poses
    # (weak feature overlap -> COLMAP places the camera in a wildly wrong spot)
    # before writing them out for stage 4 fusion. This is far more reliable to
    # do at the pose level (tens of cameras) than at the point level (millions
    # of fused points) -- a single bad pose contaminates an entire depth frame's
    # worth of points, which isn't a statistical outlier at the point level.
    all_names, all_R, all_t, all_centers = [], [], [], []
    for image_id, image in reconstruction.images.items():
        R, t = get_extrinsics(image)
        t = t * scale
        cam_center_world = -R.T @ t
        all_names.append(image.name)
        all_R.append(R)
        all_t.append(t)
        all_centers.append(cam_center_world)

    centers = np.array(all_centers)
    median_center = np.median(centers, axis=0)
    mad_center = np.median(np.abs(centers - median_center), axis=0)
    # avoid div-by-zero on a very planar trajectory
    mad_center = np.maximum(mad_center, 0.05)
    dist_in_mads = np.abs(centers - median_center) / mad_center
    is_outlier = np.any(dist_in_mads > args.pose_mad_multiplier, axis=1)

    n_outliers = is_outlier.sum()
    if n_outliers > 0:
        print(f"\nWARNING: {n_outliers} camera pose(s) rejected as positional outliers "
              f"(likely weak/incorrect registration):")
        for name, outlier, center in zip(all_names, is_outlier, centers):
            if outlier:
                print(f"  {name}  ->  world position {center.round(2).tolist()}  "
                      f"(median trajectory position: {median_center.round(2).tolist()})")
        print("These images are excluded from scaled_poses.json. If this is a large "
              "fraction of your frames, the underlying reconstruction likely has a real "
              "problem (e.g. a genuine tracking break) rather than just one bad frame -- "
              "worth checking `colmap gui` on the sparse model directly.\n")

    # Apply scale to camera poses and points, write out for stage 4 -- excluding outliers
    scaled_poses = {}
    for name, R, t, center, outlier in zip(all_names, all_R, all_t, centers, is_outlier):
        if outlier:
            continue
        scaled_poses[name] = {
            "R": R.tolist(),
            "t": t.tolist(),
            "camera_center_world": center.tolist(),
        }

    with open(dataset_dir / "scaled_poses.json", "w") as f:
        json.dump(scaled_poses, f, indent=2)

    # Save scaled sparse points for a quick visual sanity check in e.g. Open3D/CloudCompare
    xyzs = np.array([[p.xyz[0], p.xyz[1], p.xyz[2]]
                    for p in reconstruction.points3D.values()]) * scale
    colors = np.array([[p.color[0], p.color[1], p.color[2]]
                      for p in reconstruction.points3D.values()])
    write_ply(dataset_dir / "scaled_points3D.ply", xyzs, colors)

    print(
        f"Saved: {dataset_dir / 'scaled_poses.json'} ({len(scaled_poses)}/{len(all_names)} poses kept)")
    print(f"Saved: {dataset_dir / 'scaled_points3D.ply'} -- open this in Open3D/CloudCompare "
          f"and check the scale looks physically reasonable (e.g. rough tree height/spread).")


def write_ply(path, xyzs, colors):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyzs)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(xyzs, colors):
            f.write(f"{x} {y} {z} {int(r)} {int(g)} {int(b)}\n")


if __name__ == "__main__":
    main()
