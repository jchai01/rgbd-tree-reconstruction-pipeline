#!/usr/bin/env python3
"""
Stage 4.5 (v2): Align the fused point cloud to true vertical (Z-up).

Previous approach: find the largest flat surface via RANSAC and assume
it's the ground. Problem: a dense bush/hedge wall next to the tree can
have more points than the actual ground pass, so RANSAC locks onto the
wrong surface.

This version instead uses the camera poses themselves: assuming the
camera was held roughly upright while walking (normal handheld capture,
not rolled sideways), the "up" direction in each camera frame -- averaged
across the whole sequence -- gives a robust real-world gravity estimate
that has nothing to do with which surface in the scene has more points.

Ground level (for translation to Z=0) is then estimated separately, using
a RANSAC plane fit restricted to the lowest portion of the rotated cloud
-- which excludes an elevated bush wall by construction, since it won't
be in the bottom height percentile once the cloud is correctly oriented.

Usage:
    python 04b_align_gravity.py dataset/T02_d455f/fused_cloud.ply
    (expects scaled_poses.json as a sibling file, from stage 3)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def parse_args():
    p = argparse.ArgumentParser(
        description="Align point cloud to Z-up using camera orientations")
    p.add_argument("cloud_path", help="Path to fused_cloud.ply (from stage 4)")
    p.add_argument("--poses-json", default=None,
                   help="Path to scaled_poses.json (default: sibling file next to cloud_path)")
    p.add_argument("--out", default=None,
                   help="Output path (default: <name>_aligned.ply)")
    p.add_argument("--ground-percentile", type=float, default=20,
                   help="Restrict ground plane fitting to points below this Z percentile "
                        "(after rotation) -- excludes elevated structures like a bush wall")
    p.add_argument("--distance-threshold", type=float, default=0.03)
    p.add_argument("--num-iterations", type=int, default=2000)
    return p.parse_args()


def rotation_aligning_vectors(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.dot(a, b)
    if np.linalg.norm(v) < 1e-8:
        if c > 0:
            return np.eye(3)
        axis = np.array([1.0, 0.0, 0.0]) if abs(
            a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = axis - a * np.dot(axis, a)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def estimate_up_from_cameras(poses_json_path):
    """
    For each camera pose (R maps world -> camera, OpenCV/COLMAP convention:
    x-right, y-down, z-forward), 'up' in the image corresponds to camera-frame
    direction [0,-1,0]. Mapping that back to world coordinates via R^T gives
    the world-space up direction implied by that single frame. Averaging
    across all frames (assuming roughly-upright handheld capture, minimal
    roll) gives a robust gravity estimate independent of scene content.
    """
    with open(poses_json_path) as f:
        poses = json.load(f)

    up_vectors = []
    for name, pose in poses.items():
        R = np.array(pose["R"])
        cam_up = np.array([0.0, -1.0, 0.0])
        world_up = R.T @ cam_up
        up_vectors.append(world_up)

    up_vectors = np.array(up_vectors)
    mean_up = up_vectors.mean(axis=0)
    mean_up /= np.linalg.norm(mean_up)

    agreements = up_vectors @ mean_up
    print(f"Camera-derived up vector: {mean_up.round(3).tolist()} "
          f"(from {len(up_vectors)} poses, mean agreement {agreements.mean():.3f}, "
          f"min {agreements.min():.3f})")
    if agreements.mean() < 0.85:
        print("WARNING: low agreement between per-frame up estimates -- camera roll may "
              "have varied a lot during capture (e.g. tilting sideways, not just up/down), "
              "which makes this estimate less reliable. Inspect the result carefully.")
    return mean_up


def main():
    args = parse_args()
    in_path = Path(args.cloud_path)
    out_path = Path(args.out) if args.out else in_path.with_name(
        in_path.stem + "_aligned.ply")
    poses_path = Path(
        args.poses_json) if args.poses_json else in_path.parent / "scaled_poses.json"

    if not poses_path.exists():
        raise FileNotFoundError(f"Could not find {poses_path}. Pass --poses-json explicitly "
                                f"if it's not a sibling of the cloud file.")

    up_vector = estimate_up_from_cameras(poses_path)

    pcd = o3d.io.read_point_cloud(str(in_path))
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    print(f"Loaded {len(points)} points.")

    R = rotation_aligning_vectors(up_vector, np.array([0.0, 0.0, 1.0]))
    rotated = points @ R.T

    # Ground level: fit a plane restricted to the lowest points only, so an
    # elevated bush/hedge wall (which won't be in the bottom percentile once
    # orientation is correct) can't be picked instead of real ground.
    z_thresh = np.percentile(rotated[:, 2], args.ground_percentile)
    low_mask = rotated[:, 2] <= z_thresh
    print(f"Restricting ground search to bottom {args.ground_percentile}% by height "
          f"({low_mask.sum()} points, Z <= {z_thresh:.3f}m after rotation)")

    low_pcd = o3d.geometry.PointCloud()
    low_pcd.points = o3d.utility.Vector3dVector(rotated[low_mask])
    plane_model, inliers = low_pcd.segment_plane(
        distance_threshold=args.distance_threshold, ransac_n=3, num_iterations=args.num_iterations
    )
    a, b, c, d = plane_model
    ground_normal = np.array([a, b, c])
    ground_normal /= np.linalg.norm(ground_normal)
    ground_inlier_ratio = len(inliers) / low_mask.sum()
    print(f"Ground plane within low band: {len(inliers)} inliers "
          f"({ground_inlier_ratio:.1%} of low-band points), normal = {ground_normal.round(3).tolist()}")

    z_alignment = abs(ground_normal[2])
    print(f"Ground plane normal Z-alignment: {z_alignment:.3f} "
          f"({'consistent with camera-derived up' if z_alignment > 0.9 else 'WARNING: disagrees with camera-up estimate -- inspect manually'})")

    ground_z = np.median(rotated[low_mask][inliers, 2])
    translated = rotated - np.array([0, 0, ground_z])

    above = np.sum(translated[:, 2] > 0)
    below = np.sum(translated[:, 2] < 0)
    if below > above:
        print("Flipping: more points below Z=0 than above after translation.")
        flip = np.diag([1.0, -1.0, -1.0])
        translated = translated @ flip.T

    ground_z_std = np.std(translated[low_mask][inliers, 2])
    print(f"\nFlatness check: ground plane Z std = {ground_z_std*100:.2f}cm "
          f"({'looks flat/horizontal' if ground_z_std < 0.05 else 'HIGH -- inspect before trusting'})")

    pcd_aligned = o3d.geometry.PointCloud()
    pcd_aligned.points = o3d.utility.Vector3dVector(translated)
    if colors is not None:
        pcd_aligned.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(out_path), pcd_aligned)

    print(f"\nSaved: {out_path}")
    print("Verify in CloudCompare: side view should show ground as a flat horizontal line; "
          "top-down view should show the scene laid out normally.")
    print(f"\nNext: python 05_csf_ransac_dbh.py {out_path} --tree-id <ID> ...")


if __name__ == "__main__":
    main()
