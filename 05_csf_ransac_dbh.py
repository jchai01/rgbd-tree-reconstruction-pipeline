#!/usr/bin/env python3
"""
Stage 5: CSF ground filtering -> trunk isolation -> RANSAC cylinder fitting -> DBH.

1. CSF (Cloth Simulation Filter) separates ground from non-ground points.
2. Ground points are used to build a local ground-height estimate near the trunk.
3. Non-ground points are clustered; the largest/most central cluster is treated
   as the trunk.
4. A horizontal slice at (ground_height + 1.3m) is extracted -- the standard
   breast-height definition.
5. PCA gives the trunk's main axis; the slice is projected perpendicular to
   it and fit with RANSAC + least-squares circle fitting.
6. DBH = 2 * radius.

Usage:
    python 05_csf_ransac_dbh.py dataset/T01_d455f/fused_cloud.ply --tree-id T01
"""

import matplotlib.pyplot as plt
import argparse
import csv
from pathlib import Path

import numpy as np
import open3d as o3d
import CSF
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")  # no display needed, just save PNGs


def parse_args():
    p = argparse.ArgumentParser(
        description="CSF ground filtering + RANSAC DBH estimation")
    p.add_argument("cloud_path", help="Path to fused_cloud.ply (from stage 4)")
    p.add_argument("--tree-id", required=True)
    p.add_argument("--breast-height-m", type=float, default=1.3)
    p.add_argument("--use-pca-axis", action="store_true", default=False,
                   help="Estimate trunk axis via local PCA instead of trusting global Z "
                        "(gravity-aligned) -- use this only if the tree genuinely leans. "
                        "Default (off) trusts the alignment from 04b_align_gravity.py, "
                        "which avoids axis skew from branches/asymmetric material caught "
                        "in the auto-cropped trunk cluster.")
    p.add_argument("--pca-band-halfwidth-m", type=float, default=1.0,
                   help="If --use-pca-axis is set, restrict PCA to points within this "
                        "many meters of breast height, not the whole trunk cluster.")
    p.add_argument("--save-diagnostics", action="store_true", default=True,
                   help="Save cluster_labels.ply (colored DBSCAN clusters) and "
                        "circle_fit.png (RANSAC inliers/outliers + fitted circle) to "
                        "diagnostics_<tree_id>/ next to the input cloud.")
    p.add_argument("--no-save-diagnostics",
                   dest="save_diagnostics", action="store_false")
    p.add_argument("--filter-green-points", action="store_true", default=True,
                   help="Filter out green points (likely ferns/foliage on the trunk) from "
                        "the breast-height slice before circle fitting, using RGB color.")
    p.add_argument("--no-filter-green-points",
                   dest="filter_green_points", action="store_false")
    p.add_argument("--csf-cloth-resolution", type=float, default=0.1,
                   help="CSF cloth grid resolution (meters). Default airborne-LiDAR value "
                        "(0.5) is too coarse for close-range capture -- the cloth can 'climb' "
                        "a root flare or mound and misclassify lower trunk as ground. Finer "
                        "(smaller) values track the true ground surface more precisely.")
    p.add_argument("--csf-rigidness", type=int, default=3,
                   help="CSF cloth rigidness (1-3). Higher = stiffer cloth, less able to "
                        "drape up onto sloped/flared surfaces near the trunk base.")
    p.add_argument("--ground-sanity-max-z", type=float, default=0.3,
                   help="Hard cap (meters, relative to the trusted global Z=0 ground) beyond "
                        "which CSF 'ground' classifications are distrusted and reclassified "
                        "as non-ground. Catches CSF over-reach onto the trunk base.")
    p.add_argument("--assume-global-ground-zero", action="store_true", default=True,
                   help="Assume the input cloud was already aligned so true ground sits at "
                   "Z=0 (i.e. it went through 04b_align_gravity.py). The local CSF-based "
                   "ground estimate is then only trusted as a small correction, not a "
                   "wholesale replacement -- see --max-local-ground-correction-m.")
    p.add_argument("--max-local-ground-correction-m", type=float, default=0.3,
                   help="Maximum allowed deviation of the local ground estimate from Z=0, "
                        "when --assume-global-ground-zero is set. Real terrain slope under "
                        "a tree is rarely more than this; larger deviations usually mean "
                        "the local CSF/interpolation step found the wrong thing.")
    p.add_argument("--slice-halfwidth-m", type=float, default=0.05,
                   help="Half-width of the breast-height slice band")
    p.add_argument("--ransac-iterations", type=int, default=1000)
    p.add_argument("--ransac-inlier-thresh-m", type=float, default=0.01,
                   help="Distance threshold for a point to count as a RANSAC circle inlier")
    p.add_argument("--output-csv", default=None,
                   help="Append result to this CSV (creates it if missing)")
    p.add_argument("--crop-radius-m", type=float, default=2.5,
                   help="Crop to this horizontal radius around the auto-detected trunk "
                        "location before clustering. Increase if your capture radius was "
                        "wider than this, decrease if you still hit memory issues.")
    p.add_argument("--crop-height-below-m", type=float, default=0.5,
                   help="Keep points from this far below rough ground level (small margin "
                        "for noise), discard everything below")
    p.add_argument("--crop-height-above-m", type=float, default=3.0,
                   help="Keep points up to this far above rough ground level, discard "
                        "everything above -- this is usually the bigger clutter source "
                        "(canopy/background caught during tilted capture)")
    p.add_argument("--cluster-voxel-size", type=float, default=0.01,
                   help="Downsample before DBSCAN clustering to this voxel size (meters), "
                        "as a safety net against huge point counts even after cropping. "
                        "1cm is plenty of resolution for circle fitting.")
    p.add_argument("--dbscan-eps", type=float, default=0.05,
                   help="DBSCAN connectivity distance (meters). If the trunk is getting "
                        "fragmented into disconnected clusters (check cluster_labels.ply), "
                        "increase this (e.g. 0.08-0.15) to bridge small gaps.")
    p.add_argument("--dbscan-min-points", type=int, default=50,
                   help="DBSCAN minimum points per cluster")
    p.add_argument("--outlier-mad-multiplier", type=float, default=10,
                   help="Strip points beyond this many median-absolute-deviations from the "
                        "cloud's median position, before CSF runs. Lower this (e.g. 5-6) if "
                        "gross outliers are still corrupting the ground estimate; raise it "
                        "if legitimate scene extent is being cut.")
    p.add_argument("--crop-center-xy", type=str, default=None,
                   help="Manually specify trunk center as 'x,y' instead of auto-detecting "
                        "(useful if auto-detection picks the wrong peak, e.g. dense "
                        "background clutter)")
    return p.parse_args()


def run_csf(points, cloth_resolution=0.5, rigidness=2, class_threshold=0.2):
    csf = CSF.CSF()
    csf.params.bSloopSmooth = False
    csf.params.cloth_resolution = cloth_resolution
    csf.params.rigidness = rigidness
    csf.params.class_threshold = class_threshold
    csf.setPointCloud(points)
    ground_idx = CSF.VecInt()
    nonground_idx = CSF.VecInt()
    csf.do_filtering(ground_idx, nonground_idx)
    return np.array(ground_idx), np.array(nonground_idx)


def estimate_trunk_center_xy(nonground_points, ground_z, height_min=0.3, height_max=2.0, grid_size=0.1):
    """
    Auto-detect the trunk's horizontal location by finding the densest column
    of points in a plausible trunk-height band. A tree trunk is a persistent
    vertical column, so it shows up as a strong density peak in a coarse 2D
    histogram, whereas scattered background clutter doesn't.
    """
    band_mask = (nonground_points[:, 2] > ground_z + height_min) & \
                (nonground_points[:, 2] < ground_z + height_max)
    band_pts = nonground_points[band_mask]
    if len(band_pts) < 100:
        raise RuntimeError("Too few points in the trunk-height band to auto-detect trunk "
                           "location. Pass --crop-center-xy manually instead.")

    xy = band_pts[:, :2]
    x_min, y_min = xy.min(axis=0)
    x_bins = ((xy[:, 0] - x_min) / grid_size).astype(int)
    y_bins = ((xy[:, 1] - y_min) / grid_size).astype(int)
    keys = x_bins.astype(np.int64) * 100000 + y_bins.astype(np.int64)
    unique_keys, counts = np.unique(keys, return_counts=True)
    peak_key = unique_keys[np.argmax(counts)]
    peak_x_bin = peak_key // 100000
    peak_y_bin = peak_key % 100000
    center_x = x_min + (peak_x_bin + 0.5) * grid_size
    center_y = y_min + (peak_y_bin + 0.5) * grid_size
    return np.array([center_x, center_y])


def remove_gross_outliers(points, mad_multiplier=10):
    """
    Strip points that are wildly far from the bulk of the cloud -- e.g. from a
    bad camera pose or invalid depth value slipping through earlier filtering.
    Uses median + median absolute deviation (robust to the outliers themselves,
    unlike mean+std) rather than a fixed distance, since capture scale varies.

    Only checks horizontal (X, Y) distance, NOT vertical (Z). A tree capture
    has large, entirely expected vertical extent (ground to canopy) -- if Z
    were included, the ground plane's tight clustering near Z=0 dominates the
    median/MAD, making real trunk points near breast height look like extreme
    outliers purely for being tall, and get wrongly stripped before CSF ever
    sees them (this was a real bug: 38% of points removed on a ground-heavy
    capture, cutting the trunk cluster off well below breast height).
    Bad-pose-driven stray points are reliably identifiable by being far away
    sideways, not by being tall.
    """
    horizontal = points[:, :2]
    median = np.median(horizontal, axis=0)
    mad = np.median(np.abs(horizontal - median), axis=0)
    mad = np.maximum(mad, 0.01)  # avoid zero-division if one axis is very flat
    dist_in_mads = np.abs(horizontal - median) / mad
    keep_mask = np.all(dist_in_mads < mad_multiplier, axis=1)
    return points[keep_mask], keep_mask


def crop_to_radius(points, center_xy, radius):
    dists = np.linalg.norm(points[:, :2] - center_xy, axis=1)
    return points[dists < radius]


def crop_to_cylinder(points, center_xy, radius, z_min, z_max):
    dists = np.linalg.norm(points[:, :2] - center_xy, axis=1)
    mask = (dists < radius) & (points[:, 2] > z_min) & (points[:, 2] < z_max)
    return points[mask]


def isolate_trunk_cluster(nonground_points, center_xy, eps=0.05, min_points=50, voxel_size=None,
                          min_cluster_fraction=0.02):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(nonground_points)
    if voxel_size:
        n_before = len(pcd.points)
        pcd = pcd.voxel_down_sample(voxel_size)
        print(f"Downsampled for clustering: {n_before} -> {len(pcd.points)} points "
              f"(voxel size {voxel_size}m)")
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points))
    # use the (possibly downsampled) points from here on
    nonground_points = np.asarray(pcd.points)
    if labels.max() < 0:
        raise RuntimeError("DBSCAN found no clusters -- try increasing --slice-halfwidth-m "
                           "or check the fused cloud isn't mostly noise.")

    counts = np.bincount(labels[labels >= 0])
    n_clusters = len(counts)

    # Select by proximity to the crop center (the intended tree location), not
    # by point count -- a bushier/messier neighboring tree can easily have
    # more points than the actual target, especially if both fall within the
    # crop radius. Ignore tiny clusters (likely fragments/noise) via
    # min_cluster_fraction.
    min_size = max(min_points, min_cluster_fraction * len(nonground_points))
    candidates = [lbl for lbl in range(n_clusters) if counts[lbl] >= min_size]
    if not candidates:
        # fall back to all if filter too strict
        candidates = list(range(n_clusters))

    centroid_dists = {}
    for lbl in candidates:
        cluster_xy = nonground_points[labels == lbl][:, :2]
        centroid = cluster_xy.mean(axis=0)
        centroid_dists[lbl] = np.linalg.norm(centroid - center_xy)

    trunk_label = min(centroid_dists, key=centroid_dists.get)

    if n_clusters > 1:
        summary = sorted(
            [(lbl, counts[lbl], centroid_dists.get(lbl))
             for lbl in candidates],
            key=lambda x: x[2] if x[2] is not None else np.inf
        )
        print(f"DBSCAN found {n_clusters} clusters. Candidates (size, dist-to-center), "
              f"nearest first: {[(s, f'{d:.2f}m') for _, s, d in summary[:5]]}")
        print(f"Selected cluster nearest to crop center ({counts[trunk_label]} points, "
              f"{centroid_dists[trunk_label]:.2f}m from center) as trunk -- NOT necessarily "
              f"the largest. Check diagnostics/cluster_labels.ply to confirm.")

    return nonground_points[labels == trunk_label], nonground_points, labels, trunk_label


def save_cluster_visualization(all_points, labels, trunk_label, out_path):
    """Color every DBSCAN cluster distinctly (trunk = red, everything else = a
    distinct color per cluster, noise = gray) and save as PLY for CloudCompare/
    Blender inspection."""
    colors = np.zeros((len(all_points), 3))
    rng = np.random.default_rng(0)
    unique_labels = np.unique(labels)
    palette = {lbl: rng.uniform(0.2, 1.0, size=3)
               for lbl in unique_labels if lbl != trunk_label}
    for lbl in unique_labels:
        mask = labels == lbl
        if lbl == trunk_label:
            colors[mask] = [1.0, 0.0, 0.0]  # trunk = red, unmistakable
        elif lbl == -1:
            colors[mask] = [0.5, 0.5, 0.5]  # DBSCAN noise = gray
        else:
            colors[mask] = palette[lbl]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(out_path), pcd)
    print(f"Saved cluster visualization (trunk=red): {out_path}")


def save_circle_fit_plot(points_2d, center, radius, inlier_mask, out_path, tree_id):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(points_2d[~inlier_mask, 0], points_2d[~inlier_mask, 1],
               c="lightgray", s=3, label=f"outliers ({(~inlier_mask).sum()})")
    ax.scatter(points_2d[inlier_mask, 0], points_2d[inlier_mask, 1],
               c="green", s=3, label=f"inliers ({inlier_mask.sum()})")
    circle = plt.Circle(center, radius, fill=False,
                        color="red", linewidth=2, label="fitted circle")
    ax.add_patch(circle)
    ax.scatter(*center, c="red", marker="+", s=100)
    ax.set_aspect("equal")
    ax.set_title(f"{tree_id}: RANSAC circle fit (DBH = {2*radius*100:.1f}cm)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("meters")
    ax.set_ylabel("meters")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved circle fit plot: {out_path}")


def fit_circle_ransac(points_2d, iterations, inlier_thresh):
    """RANSAC circle fit on 2D points, refined with least-squares (Taubin-ish) on inliers."""
    best_inliers = None
    best_count = 0
    n = len(points_2d)
    rng = np.random.default_rng(42)

    for _ in range(iterations):
        idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = points_2d[idx]
        center, radius = circle_from_3_points(p1, p2, p3)
        if center is None:
            continue
        dists = np.abs(np.linalg.norm(points_2d - center, axis=1) - radius)
        inliers = dists < inlier_thresh
        count = inliers.sum()
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 10:
        raise RuntimeError(f"RANSAC circle fit failed to find a good model "
                           f"(best inlier count: {best_count}/{n}). "
                           f"This likely means poor trunk coverage at breast height.")

    center, radius = least_squares_circle(points_2d[best_inliers])
    inlier_ratio = best_count / n
    return center, radius, inlier_ratio, best_inliers


def circle_from_3_points(p1, p2, p3):
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None, None
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2)
          * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2)
          * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    center = np.array([ux, uy])
    radius = np.linalg.norm(p1 - center)
    return center, radius


def lookup_original_colors(query_points, original_points, original_colors):
    """Vectorized nearest-neighbor color lookup via scipy cKDTree -- much faster
    than a per-point Open3D query loop for large point counts."""
    tree = cKDTree(original_points)
    _, idx = tree.query(query_points, k=1)
    return original_colors[idx]


def filter_green_points(slice_pts, original_points, original_colors, hue_min=0.20, hue_max=0.45,
                        sat_min=0.15):
    """
    Look up the original RGB color for each slice point (via nearest-neighbor,
    since points may have been voxel-downsampled and lost exact correspondence
    to the source colored cloud), and filter out points whose color falls in
    the green range -- likely ferns/foliage rather than bark.

    hue_min/hue_max are in the 0-1 HSV convention (green is roughly 0.25-0.42
    in this convention, i.e. 90-150 degrees on a 0-360 scale). sat_min avoids
    filtering out desaturated/grayish points that happen to have a green-ish
    hue but aren't visually "green" (e.g. some bark under certain lighting).
    """
    rgb = lookup_original_colors(slice_pts, original_points, original_colors)
    # Vectorized RGB->HSV (avoids a Python-level colorsys loop)
    maxc = rgb.max(axis=1)
    minc = rgb.min(axis=1)
    v = maxc
    delta = maxc - minc
    s = np.divide(delta, maxc, out=np.zeros_like(maxc), where=maxc != 0)

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    h = np.zeros_like(maxc)
    mask = delta > 1e-8
    r_max = mask & (maxc == r)
    g_max = mask & (maxc == g)
    b_max = mask & (maxc == b)
    h[r_max] = ((g[r_max] - b[r_max]) / delta[r_max]) % 6
    h[g_max] = ((b[g_max] - r[g_max]) / delta[g_max]) + 2
    h[b_max] = ((r[b_max] - g[b_max]) / delta[b_max]) + 4
    h = (h / 6) % 1.0

    is_green = (h >= hue_min) & (h <= hue_max) & (s >= sat_min)
    # keep_mask, and the looked-up colors (reused for visualization)
    return ~is_green, rgb


def save_slice_highlight(trunk_pts, slice_mask, original_points, original_colors, out_path):
    """Show the full trunk cluster in its real colors, with the breast-height
    slice band recolored bright magenta so it's obvious exactly where on the
    tree the measurement was taken."""
    colors = lookup_original_colors(
        trunk_pts, original_points, original_colors)
    colors = colors.copy()
    # magenta, unmistakable against bark/foliage
    colors[slice_mask] = [1.0, 0.0, 1.0]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(trunk_pts)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(out_path), pcd)
    print(
        f"Saved slice location visualization (slice band=magenta): {out_path}")


def save_green_filter_diagnostic(slice_pts_before, keep_mask, slice_colors, out_path):
    """Show the breast-height slice with kept points in their real color and
    filtered-out (likely fern/foliage) points recolored bright red, so you can
    visually confirm the filter is targeting the right points."""
    colors = slice_colors.copy()
    colors[~keep_mask] = [1.0, 0.0, 0.0]  # red = flagged as green/removed

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(slice_pts_before)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(out_path), pcd)
    print(
        f"Saved green-filter diagnostic (removed points=red, kept=original color): {out_path}")


def least_squares_circle(points_2d):
    """Algebraic (Kasa) least-squares circle fit -- fine for a RANSAC-cleaned inlier set."""
    x = points_2d[:, 0]
    y = points_2d[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x**2 + y**2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx = sol[0] / 2
    cy = sol[1] / 2
    radius = np.sqrt(sol[2] + cx**2 + cy**2)
    return np.array([cx, cy]), radius


def main():
    args = parse_args()
    pcd = o3d.io.read_point_cloud(args.cloud_path)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    print(f"Loaded {len(points)} points" +
          (" (with color)" if colors is not None else " (NO COLOR -- fern filtering will be skipped)") + ".")
    original_points_for_color_lookup = points.copy()
    original_colors_for_color_lookup = colors.copy() if colors is not None else None

    points, keep_mask = remove_gross_outliers(
        points, args.outlier_mad_multiplier)
    n_removed = (~keep_mask).sum()
    print(f"Gross outlier filter: removed {n_removed} points "
          f"({100*n_removed/len(keep_mask):.3f}%) before CSF.")
    if n_removed > 0.05 * len(keep_mask):
        print("WARNING: >5% of points removed as outliers -- this is a lot. Inspect the "
              "cloud in CloudCompare before trusting downstream results; this may indicate "
              "a real bug (e.g. bad camera poses from stage 3) rather than a few stray points.")

    print("Running CSF ground filtering...")
    ground_idx, nonground_idx = run_csf(
        points, cloth_resolution=args.csf_cloth_resolution, rigidness=args.csf_rigidness
    )
    ground_pts = points[ground_idx]
    nonground_pts = points[nonground_idx]
    print(f"Ground: {len(ground_pts)}  Non-ground: {len(nonground_pts)}")
    if len(ground_pts) < 20:
        raise RuntimeError("Too few ground points found -- CSF params likely need tuning "
                           "for this capture (they're tuned by default for airborne LiDAR, "
                           "not close-range handheld data). Try adjusting cloth_resolution "
                           "in run_csf().")

    # Sanity correction: CSF's cloth can 'climb' a root flare or mound and
    # misclassify lower trunk material as ground, especially with close-range
    # dense capture (CSF is tuned by default for sparser airborne LiDAR).
    # Since we already have a trusted global ground reference (Z=0, from
    # 04b_align_gravity.py), reclassify any CSF 'ground' point that's
    # implausibly high as non-ground instead.
    if args.assume_global_ground_zero:
        false_ground_mask = ground_pts[:, 2] > args.ground_sanity_max_z
        n_reclassified = false_ground_mask.sum()
        if n_reclassified > 0:
            print(f"CSF sanity correction: reclassifying {n_reclassified} points "
                  f"(Z > {args.ground_sanity_max_z}m) from ground back to non-ground "
                  f"-- likely CSF climbing a root flare/mound onto the trunk base.")
            nonground_pts = np.vstack(
                [nonground_pts, ground_pts[false_ground_mask]])
            ground_pts = ground_pts[~false_ground_mask]
            print(
                f"After correction -- Ground: {len(ground_pts)}  Non-ground: {len(nonground_pts)}")

    print("Isolating trunk cluster...")

    # Crop to a rough neighborhood around the trunk before clustering -- running
    # DBSCAN on a full outdoor scene (background trees, wide ground pass, etc.)
    # is what causes OOM kills on large point counts.
    # Use the trusted global ground reference (Z=0, established by
    # 04b_align_gravity.py) for the crop height band -- NOT an independently
    # computed median of all CSF ground points, which can be pulled off by
    # sloped terrain, the wide ground pass, or bush-adjacent misclassification
    # elsewhere in the scene. This is the same "trust global alignment" logic
    # applied to the local ground estimate later in this script.
    if args.assume_global_ground_zero:
        rough_ground_z = 0.0
    else:
        rough_ground_z = float(np.median(ground_pts[:, 2]))
    print(f"Using ground reference for cropping: {rough_ground_z:.3f} m "
          f"({'trusting global Z=0 alignment' if args.assume_global_ground_zero else 'from CSF median'})")
    if args.crop_center_xy:
        center_xy = np.array([float(v)
                             for v in args.crop_center_xy.split(",")])
        print(f"Using manual crop center: {center_xy}")
    else:
        center_xy = estimate_trunk_center_xy(nonground_pts, rough_ground_z)
        print(f"Auto-detected trunk center (xy): {center_xy}")

    cropped_nonground = crop_to_cylinder(
        nonground_pts, center_xy, args.crop_radius_m,
        z_min=rough_ground_z - args.crop_height_below_m,
        z_max=rough_ground_z + args.crop_height_above_m,
    )
    print(f"Cropped to {args.crop_radius_m}m radius, "
          f"[{-args.crop_height_below_m}, +{args.crop_height_above_m}]m height band: "
          f"{len(nonground_pts)} -> {len(cropped_nonground)} points")
    if len(cropped_nonground) < 200:
        raise RuntimeError("Crop left too few points -- the auto-detected center is likely "
                           "wrong (e.g. background clutter was denser than the trunk in "
                           "the height band checked). Try passing --crop-center-xy manually "
                           "-- you can find a good value by inspecting the cloud in "
                           "CloudCompare and reading off the trunk's approximate x,y.")

    trunk_pts, all_cluster_pts, cluster_labels, trunk_label = isolate_trunk_cluster(
        cropped_nonground, center_xy, eps=args.dbscan_eps, min_points=args.dbscan_min_points,
        voxel_size=args.cluster_voxel_size
    )
    print(f"Trunk cluster: {len(trunk_pts)} points")
    cluster_height_span = trunk_pts[:, 2].max() - trunk_pts[:, 2].min()
    if cluster_height_span < 1.0:
        print(f"WARNING: selected cluster only spans {cluster_height_span:.2f}m vertically -- "
              f"suspiciously short for a tree trunk (likely a stump/root-flare fragment from "
              f"DBSCAN fragmentation, not the full trunk). Check cluster_labels.ply for other "
              f"nearby clusters that might be the real trunk shaft, and consider increasing "
              f"--dbscan-eps to bridge the gap causing the fragmentation.")

    if args.save_diagnostics:
        diag_dir = Path(args.cloud_path).parent / f"diagnostics_{args.tree_id}"
        diag_dir.mkdir(exist_ok=True)
        save_cluster_visualization(all_cluster_pts, cluster_labels, trunk_label,
                                   diag_dir / "cluster_labels.ply")

    # Also crop ground points to the same neighborhood -- keeps the local-height
    # interpolation fast and avoids using distant, less-relevant ground points.
    ground_pts = crop_to_radius(ground_pts, center_xy, args.crop_radius_m)

    # Local ground height near the trunk (interpolated from nearby ground points)
    trunk_xy_centroid = trunk_pts[:, :2].mean(axis=0)
    ground_z_local = griddata(
        ground_pts[:, :2], ground_pts[:, 2], trunk_xy_centroid, method="nearest")
    ground_z_local = float(np.atleast_1d(ground_z_local)[0])
    print(f"Local CSF-based ground estimate: {ground_z_local:.3f} m")

    if args.assume_global_ground_zero:
        if abs(ground_z_local) > args.max_local_ground_correction_m:
            print(f"WARNING: local estimate ({ground_z_local:.3f}m) deviates more than "
                  f"--max-local-ground-correction-m ({args.max_local_ground_correction_m}m) "
                  f"from the expected Z=0 ground (from 04b_align_gravity.py). This local "
                  f"estimate is being distrusted -- falling back to Z=0. If your terrain "
                  f"genuinely slopes this much, raise --max-local-ground-correction-m; "
                  f"otherwise this points to the local CSF/crop step finding the wrong "
                  f"surface near the trunk.")
            ground_z = 0.0
        else:
            ground_z = ground_z_local
    else:
        ground_z = ground_z_local
    print(f"Using ground height: {ground_z:.3f} m")

    # Extract breast-height slice (compute target_z first, needed below for
    # optional local-band axis estimation)
    target_z = ground_z + args.breast_height_m

    if args.use_pca_axis:
        # Restrict PCA to a local band near breast height, NOT the whole
        # trunk_pts cluster (which can include branches/asymmetric material
        # from the auto-crop) -- PCA over the full cluster gets skewed by
        # that asymmetry, tilting the axis away from the true stem direction
        # and causing the breast-height circle to project as a foreshortened
        # ellipse (undersized RANSAC fit). This mirrors the fix already
        # applied in 05b_dbh_from_manual_crop.py.
        band_mask = np.abs(trunk_pts[:, 2] -
                           target_z) < args.pca_band_halfwidth_m
        pca_pts = trunk_pts[band_mask]
        if len(pca_pts) < 100:
            print(
                "WARNING: too few points in local PCA band, falling back to global Z axis.")
            axis = np.array([0.0, 0.0, 1.0])
        else:
            centered = pca_pts - pca_pts.mean(axis=0)
            cov = np.cov(centered.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            axis = eigvecs[:, np.argmax(eigvals)]
            if axis[2] < 0:
                axis = -axis
            tilt_deg = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
            print(f"Local PCA axis tilt from vertical: {tilt_deg:.1f} degrees")
    else:
        # Trust the gravity alignment already done (04b_align_gravity.py) --
        # for a normal upright tree this is more robust than PCA, which is
        # vulnerable to being skewed by branches/asymmetric material caught
        # in the auto-cropped trunk cluster.
        axis = np.array([0.0, 0.0, 1.0])

    slice_mask = np.abs(trunk_pts[:, 2] - target_z) < args.slice_halfwidth_m
    slice_pts = trunk_pts[slice_mask]
    print(f"Breast-height slice ({target_z:.3f} m +/- {args.slice_halfwidth_m} m): "
          f"{len(slice_pts)} points")

    if args.save_diagnostics:
        diag_dir = Path(args.cloud_path).parent / f"diagnostics_{args.tree_id}"
        diag_dir.mkdir(exist_ok=True)
        save_slice_highlight(trunk_pts, slice_mask, original_points_for_color_lookup,
                             original_colors_for_color_lookup, diag_dir / "slice_location.ply")

    if len(slice_pts) < 30:
        # Show where the trunk cluster's points actually are in height, relative
        # to the target slice -- much more actionable than a dead-end error.
        rel_heights = trunk_pts[:, 2] - ground_z
        print(f"\nTrunk cluster height range (relative to ground): "
              f"{rel_heights.min():.2f}m to {rel_heights.max():.2f}m")
        hist_counts, hist_edges = np.histogram(rel_heights, bins=20)
        print("Height distribution of trunk cluster points (relative to ground):")
        for count, lo, hi in zip(hist_counts, hist_edges[:-1], hist_edges[1:]):
            bar = "#" * int(50 * count / max(hist_counts.max(), 1))
            marker = " <- target" if lo <= args.breast_height_m <= hi else ""
            print(f"  {lo:5.2f}-{hi:5.2f}m: {count:6d} {bar}{marker}")

        raise RuntimeError("Too few points in the breast-height slice for a reliable fit. "
                           "Check the height distribution above -- if there's a real gap "
                           "around your target height, this points to a coverage issue "
                           "during capture (occlusion, or the loop drifted away from chest "
                           "height for that stretch) rather than something fixable by "
                           "widening --slice-halfwidth-m alone.")

    if args.filter_green_points and original_colors_for_color_lookup is not None:
        print(
            "Filtering likely fern/foliage points (green) from the slice using RGB color...")
        slice_pts_before_filter = slice_pts.copy()
        keep_mask, slice_colors = filter_green_points(slice_pts, original_points_for_color_lookup,
                                                      original_colors_for_color_lookup)
        n_filtered = (~keep_mask).sum()
        print(
            f"Removed {n_filtered}/{len(slice_pts)} points as likely green foliage.")

        if args.save_diagnostics:
            save_green_filter_diagnostic(slice_pts_before_filter, keep_mask, slice_colors,
                                         diag_dir / "green_filter.ply")

        if n_filtered > 0:
            slice_pts = slice_pts[keep_mask]
            print(f"Slice after green filtering: {len(slice_pts)} points")
        if len(slice_pts) < 30:
            raise RuntimeError("Too few points remain after filtering green foliage points -- "
                               "the fern coverage may be extensive enough that most of the "
                               "breast-height band is obscured. Consider re-capturing this "
                               "tree after clearing the ferns, or try "
                               "--no-filter-green-points to inspect the raw (contaminated) "
                               "fit for comparison.")

    # Project slice onto plane perpendicular to trunk axis (reduces to 2D circle fit)
    z_axis = axis
    arbitrary = np.array([1.0, 0.0, 0.0]) if abs(
        z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(z_axis, arbitrary)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    centered_slice = slice_pts - slice_pts.mean(axis=0)
    proj_x = centered_slice @ x_axis
    proj_y = centered_slice @ y_axis
    points_2d = np.column_stack([proj_x, proj_y])

    print("Fitting circle (RANSAC + least-squares refinement)...")
    center_2d, radius, inlier_ratio, inlier_mask = fit_circle_ransac(
        points_2d, args.ransac_iterations, args.ransac_inlier_thresh_m
    )
    dbh_m = 2 * radius

    print(f"\n=== Result: {args.tree_id} ===")
    print(f"DBH: {dbh_m*100:.2f} cm")
    print(f"RANSAC inlier ratio: {inlier_ratio:.2%} "
          f"({'looks solid' if inlier_ratio > 0.7 else 'LOW -- inspect this fit before trusting it'})")

    if args.save_diagnostics:
        diag_dir = Path(args.cloud_path).parent / f"diagnostics_{args.tree_id}"
        diag_dir.mkdir(exist_ok=True)
        save_circle_fit_plot(points_2d, center_2d, radius, inlier_mask,
                             diag_dir / "circle_fit.png", args.tree_id)

    if args.output_csv:
        csv_path = Path(args.output_csv)
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["tree_id", "cloud_path", "dbh_cm", "inlier_ratio",
                                 "n_slice_points", "ground_z_m"])
            writer.writerow([args.tree_id, args.cloud_path, round(dbh_m*100, 2),
                             round(inlier_ratio, 4), len(slice_pts), round(ground_z, 3)])
        print(f"Appended to {csv_path}")


if __name__ == "__main__":
    main()
