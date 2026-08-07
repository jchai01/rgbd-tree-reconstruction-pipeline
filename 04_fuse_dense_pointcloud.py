#!/usr/bin/env python3
"""
Stage 4: Fuse dense geometry using scaled camera poses + raw depth maps (TSDF).

For each frame, back-projects the depth map into 3D using the RealSense
intrinsics and scaled camera pose, integrating into a TSDF volume (Open3D
ScalableTSDFVolume) rather than naive point accumulation -- this averages
noisy depth across views and extracts a cleaner surface at the zero
crossing of the signed distance field.

DESPECKLING: before integration, each depth frame is checked for isolated
small islands of valid depth surrounded by invalid pixels -- a signature
of sunlight interference on solid-state LiDAR (L515), which can drop
depth validity in a scattered, speckled pattern rather than one clean
gap. Left unfiltered, TSDF integrates these speckles as if they were real
surface, corrupting the fused cloud even when the RGB-based sparse SfM
reconstruction (stages 2-3) looks fine, since that never touches depth at
all. Connected-component analysis removes islands below a minimum pixel
count before each frame is integrated.

Usage:
    python 04_fuse_dense_pointcloud.py dataset/T01_d455f --max-depth-m 3.0
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy import ndimage


def parse_args():
    p = argparse.ArgumentParser(
        description="Fuse dense point cloud from depth + scaled poses (TSDF)")
    p.add_argument("dataset_dir", help="Stage-1 dataset dir (rgb/, depth/, intrinsics.json, "
                   "scaled_poses.json from stage 3)")
    p.add_argument("--voxel-size", type=float, default=0.005,
                   help="Voxel size in meters for final downsampling (0.005 = 5mm)")
    p.add_argument("--max-depth-m", type=float, default=3.0)
    p.add_argument("--min-depth-m", type=float, default=0.2)

    p.add_argument("--tsdf-voxel-size", type=float, default=0.005,
                   help="TSDF grid resolution in meters. Pair with --sdf-trunc at "
                        "roughly a 4x ratio (see session notes on TSDF concepts).")
    p.add_argument("--sdf-trunc", type=float, default=0.02,
                   help="Truncation distance for TSDF (typically ~4x tsdf-voxel-size).")

    p.add_argument("--despeckle", action="store_true", default=True,
                   help="Remove isolated small islands of valid depth before "
                        "integration -- catches sunlight-interference speckling "
                        "(especially relevant for L515). Enabled by default.")
    p.add_argument("--no-despeckle", dest="despeckle", action="store_false")
    p.add_argument("--min-speckle-region-px", type=int, default=80,
                   help="After merging nearby fragments (see --speckle-closing-radius-px), "
                        "groups with fewer than this many ORIGINAL valid pixels are "
                        "discarded as speckle noise. Lower if genuine surface is still "
                        "being removed; raise if speckle noise is still getting through.")
    p.add_argument("--speckle-closing-radius-px", type=int, default=3,
                   help="Morphological closing radius (pixels) used to merge nearby "
                        "fragments before size filtering -- bridges gaps from scattered "
                        "dropout so real-but-fragmented surface isn't penalized the same "
                        "as truly isolated speckle noise. Increase if real surface is "
                        "still getting broken up; set to 0 to disable closing entirely.")

    p.add_argument("--sor-neighbors", type=int, default=30,
                   help="Statistical outlier removal: neighbors to consider")
    p.add_argument("--sor-std-ratio", type=float, default=1.5,
                   help="Statistical outlier removal: std deviation threshold")
    return p.parse_args()


def despeckle_depth(depth_m, min_region_px, closing_radius_px=3):
    """
    Remove small isolated connected components of valid depth -- these are
    speckled dropout artifacts, not real surface.

    Uses morphological closing BEFORE labeling: under severe interference,
    real surface (e.g. trunk bark) can itself get chopped into small
    fragments by scattered dropout, not just background noise. Judging
    fragment size on the raw mask alone would penalize real-but-fragmented
    surface the same as truly isolated speckle noise. Closing merges
    fragments that are physically close together (likely interrupted real
    surface) into one group before the size threshold is applied -- only
    fragments that remain small/isolated even after closing get removed.
    """
    valid_mask = depth_m > 0
    if closing_radius_px > 0:
        structure = np.ones(
            (closing_radius_px * 2 + 1, closing_radius_px * 2 + 1))
        closed_mask = ndimage.binary_closing(valid_mask, structure=structure)
    else:
        closed_mask = valid_mask

    labeled, n_components = ndimage.label(closed_mask)
    if n_components == 0:
        return depth_m, 0, 0

    # Size each merged group by its ORIGINAL valid pixel count (not the
    # closed/dilated count) -- closing only decides grouping, not which
    # pixels count toward size.
    group_sizes = ndimage.sum(valid_mask, labeled, range(1, n_components + 1))
    small_groups = np.where(group_sizes < min_region_px)[0] + 1
    if len(small_groups) > 0:
        remove_mask = np.isin(labeled, small_groups) & valid_mask
        depth_m = depth_m.copy()
        depth_m[remove_mask] = 0
    return depth_m, n_components, len(small_groups)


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

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=args.tsdf_voxel_size,
        sdf_trunc=args.sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )

    n_frames_used = 0
    total_speckle_components_removed = 0
    frames_with_despeckling = 0

    for name, pose in sorted(poses.items()):
        rgb_path = rgb_dir / name
        depth_path = depth_dir / (Path(name).stem + ".png")
        if not rgb_path.exists() or not depth_path.exists():
            continue

        color_img = cv2.imread(str(rgb_path))
        color_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue

        depth_m = (depth_raw.astype(np.float32) * depth_scale)
        depth_m[(depth_m < args.min_depth_m) |
                (depth_m > args.max_depth_m)] = 0

        if args.despeckle:
            depth_m, n_components, n_removed = despeckle_depth(
                depth_m, args.min_speckle_region_px, args.speckle_closing_radius_px
            )
            if n_removed > 0:
                frames_with_despeckling += 1
                total_speckle_components_removed += n_removed

        color_o3d = o3d.geometry.Image(np.ascontiguousarray(color_img))
        depth_o3d = o3d.geometry.Image(depth_m)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0,
            depth_trunc=args.max_depth_m,
            convert_rgb_to_intensity=False
        )

        R = np.array(pose["R"])
        t = np.array(pose["t"])
        cam_from_world = np.eye(4)
        cam_from_world[:3, :3] = R
        cam_from_world[:3, 3] = t

        volume.integrate(rgbd, o3d_intrinsic, cam_from_world)
        n_frames_used += 1

    if n_frames_used == 0:
        raise RuntimeError("No frames were fused -- check that rgb/depth filenames match "
                           "the names in scaled_poses.json.")

    print(f"Integrated {n_frames_used} frames into TSDF volume.")
    if args.despeckle:
        pct = frames_with_despeckling / n_frames_used
        print(f"Despeckling: {frames_with_despeckling}/{n_frames_used} frames had speckle "
              f"regions removed ({total_speckle_components_removed} small components total).")
        if pct > 0.3:
            print("High despeckling rate -- suggests significant sunlight interference "
                  "on this capture (common for L515 outdoors in direct sun).")

    pcd = volume.extract_point_cloud()
    print(f"Extracted {len(pcd.points)} raw surface points from TSDF.")

    fused = pcd.voxel_down_sample(voxel_size=args.voxel_size)
    print(
        f"After voxel downsample ({args.voxel_size}m): {len(fused.points)} points.")

    fused, _ = fused.remove_statistical_outlier(
        nb_neighbors=args.sor_neighbors, std_ratio=args.sor_std_ratio
    )
    print(f"After outlier removal: {len(fused.points)} points.")

    out_path = dataset_dir / "fused_cloud.ply"
    o3d.io.write_point_cloud(str(out_path), fused)
    print(f"Saved: {out_path}")
    print("Next: run 04b_align_gravity.py, then 05_csf_ransac_dbh.py on this file.")


if __name__ == "__main__":
    main()
