#!/usr/bin/env python3
"""
Stage 4: Fuse dense geometry using scaled camera poses + raw depth maps.

For each frame, back-projects the depth map into 3D using the RealSense
intrinsics, transforms those points into world coordinates using the
scaled camera pose from stage 3, and accumulates everything into one
dense colored point cloud. This uses the sensor's actual depth
measurements directly (rather than COLMAP's own derived stereo depth),
which is generally more accurate at close range.

Outputs a cleaned, voxel-downsampled fused_cloud.ply ready for the
CSF -> RANSAC pipeline (stage 5).

Usage:
    python 04_fuse_dense_pointcloud.py dataset/T01_d455f --voxel-size 0.005
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def parse_args():
    p = argparse.ArgumentParser(description="Fuse dense point cloud from depth + scaled poses")
    p.add_argument("dataset_dir", help="Stage-1 dataset dir (rgb/, depth/, intrinsics.json, "
                                        "scaled_poses.json from stage 3)")
    p.add_argument("--voxel-size", type=float, default=0.005,
                   help="Voxel size in meters for downsampling (0.005 = 5mm, reasonable "
                        "for trunk-scale detail without an unmanageable point count)")
    p.add_argument("--max-depth-m", type=float, default=8.0)
    p.add_argument("--min-depth-m", type=float, default=0.2)
    p.add_argument("--sor-neighbors", type=int, default=20,
                   help="Statistical outlier removal: neighbors to consider")
    p.add_argument("--sor-std-ratio", type=float, default=2.0,
                   help="Statistical outlier removal: std deviation threshold")
    return p.parse_args()


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    rgb_dir = dataset_dir / "rgb"
    depth_dir = dataset_dir / "depth"

    with open(dataset_dir / "intrinsics.json") as f:
        intr = json.load(f)
    depth_scale = intr["depth_scale_m_per_unit"]
    o3d_intrinsic = o3d.camera.PinholeCameraIntrinsic(
        intr["width"], intr["height"], intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    )

    with open(dataset_dir / "scaled_poses.json") as f:
        poses = json.load(f)

    fused = o3d.geometry.PointCloud()
    n_frames_used = 0

    for name, pose in poses.items():
        rgb_path = rgb_dir / name
        depth_path = depth_dir / (Path(name).stem + ".png")
        if not rgb_path.exists() or not depth_path.exists():
            continue

        color_img = cv2.imread(str(rgb_path))
        color_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue

        color_o3d = o3d.geometry.Image(np.ascontiguousarray(color_img))
        depth_m = (depth_raw.astype(np.float32) * depth_scale)
        depth_m[(depth_m < args.min_depth_m) | (depth_m > args.max_depth_m)] = 0
        depth_o3d = o3d.geometry.Image(depth_m)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d, depth_scale=1.0, depth_trunc=args.max_depth_m,
            convert_rgb_to_intensity=False
        )

        # cam_from_world -> need world_from_cam (camera-to-world) for Open3D's extrinsic convention
        R = np.array(pose["R"])
        t = np.array(pose["t"])
        cam_from_world = np.eye(4)
        cam_from_world[:3, :3] = R
        cam_from_world[:3, 3] = t

        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, o3d_intrinsic, extrinsic=cam_from_world)
        fused += pcd
        n_frames_used += 1

    if n_frames_used == 0:
        raise RuntimeError("No frames were fused -- check that rgb/depth filenames match "
                            "the names in scaled_poses.json.")

    print(f"Fused {n_frames_used} frames, {len(fused.points)} raw points before cleanup.")

    fused = fused.voxel_down_sample(voxel_size=args.voxel_size)
    print(f"After voxel downsample ({args.voxel_size}m): {len(fused.points)} points.")

    fused, _ = fused.remove_statistical_outlier(
        nb_neighbors=args.sor_neighbors, std_ratio=args.sor_std_ratio
    )
    print(f"After outlier removal: {len(fused.points)} points.")

    out_path = dataset_dir / "fused_cloud.ply"
    o3d.io.write_point_cloud(str(out_path), fused)
    print(f"Saved: {out_path}")
    print("Next: run 05_csf_ransac_dbh.py on this file.")


if __name__ == "__main__":
    main()
