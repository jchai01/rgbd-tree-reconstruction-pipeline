#!/usr/bin/env python3
"""
DBH from a manually-cropped trunk point cloud.

Bypasses auto-center-detection, cylinder cropping, and DBSCAN clustering
entirely -- for use when the automated trunk isolation keeps picking the
wrong thing (fragmentation, neighboring tree/bush confusion, etc).

Workflow:
    1. Open fused_cloud_aligned.ply in CloudCompare.
    2. Manually select just the target tree's trunk (a generous chunk --
       doesn't need to be perfectly tight, CSF + the height slice will
       still do their job).
    3. Export the selection as a new PLY (e.g. T02_trunk_manual.ply).
    4. Run this script on that file.

Still does: CSF ground filtering, gravity-frame-consistent ground reference
(assumes input is already aligned via 04b_align_gravity.py), breast-height
slicing, green/fern filtering, RANSAC circle fit, and the same diagnostic
visualizations as the full pipeline.

Usage:
    python 05b_dbh_from_manual_crop.py T02_trunk_manual.ply --tree-id T02 \\
        --output-csv results.csv
"""

import matplotlib.pyplot as plt
import argparse
import csv
from pathlib import Path

import numpy as np
import open3d as o3d
import CSF
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")


def parse_args():
    p = argparse.ArgumentParser(
        description="DBH from a manually-cropped trunk cloud")
    p.add_argument(
        "cloud_path", help="Manually-cropped trunk PLY (from CloudCompare)")
    p.add_argument("--tree-id", required=True)
    p.add_argument("--breast-height-m", type=float, default=1.3)
    p.add_argument("--slice-halfwidth-m", type=float, default=0.05)
    p.add_argument("--csf-cloth-resolution", type=float, default=0.1)
    p.add_argument("--csf-rigidness", type=int, default=3)
    p.add_argument("--ground-sanity-max-z", type=float, default=0.3,
                   help="Trust global Z=0 (from alignment) over CSF's own ground estimate "
                        "beyond this deviation")
    p.add_argument("--use-pca-axis", action="store_true", default=False,
                   help="Estimate trunk axis via local PCA instead of trusting global Z "
                        "(gravity-aligned) -- use this only if the tree genuinely leans. "
                        "Default (off) trusts the alignment from 04b_align_gravity.py, "
                        "which avoids axis skew from an asymmetric crown.")
    p.add_argument("--pca-band-halfwidth-m", type=float, default=1.0,
                   help="If --use-pca-axis is set, restrict PCA to points within this "
                        "many meters of breast height, NOT the whole trunk+crown -- "
                        "prevents canopy asymmetry from skewing the axis estimate.")
    p.add_argument("--ransac-iterations", type=int, default=1000)
    p.add_argument("--ransac-inlier-thresh-m", type=float, default=0.01)
    p.add_argument("--filter-green-points", action="store_true", default=True)
    p.add_argument("--no-filter-green-points",
                   dest="filter_green_points", action="store_false")
    p.add_argument("--output-csv", default=None)
    p.add_argument("--save-diagnostics", action="store_true", default=True)
    p.add_argument("--no-save-diagnostics",
                   dest="save_diagnostics", action="store_false")
    return p.parse_args()


def run_csf(points, cloth_resolution, rigidness, class_threshold=0.2):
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


def circle_from_3_points(p1, p2, p3):
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None, None
    ux = ((ax**2+ay**2)*(by-cy) + (bx**2+by**2)
          * (cy-ay) + (cx**2+cy**2)*(ay-by)) / d
    uy = ((ax**2+ay**2)*(cx-bx) + (bx**2+by**2)
          * (ax-cx) + (cx**2+cy**2)*(bx-ax)) / d
    center = np.array([ux, uy])
    return center, np.linalg.norm(p1 - center)


def least_squares_circle(points_2d):
    x, y = points_2d[:, 0], points_2d[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x**2 + y**2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0]/2, sol[1]/2
    return np.array([cx, cy]), np.sqrt(sol[2] + cx**2 + cy**2)


def fit_circle_ransac(points_2d, iterations, inlier_thresh, min_radius_m=0.02, max_radius_m=2.0):
    """
    RANSAC circle fit, bounded to physically plausible tree radii.

    Without this bound, a near-collinear 3-point sample can produce a huge,
    numerically unstable "circle" that looks locally flat -- and if the real
    data is itself concentrated on a shallow arc (partial circumference
    coverage), that degenerate flat circle can spuriously win by accumulating
    more inliers than a correctly-sized one, since both are nearly straight
    lines locally. Bounding radius to a sane range (min_radius_m,
    max_radius_m) prevents this failure mode outright.
    """
    best_inliers, best_count = None, 0
    n = len(points_2d)
    rng = np.random.default_rng(42)
    n_degenerate_rejected = 0
    for _ in range(iterations):
        idx = rng.choice(n, size=3, replace=False)
        center, radius = circle_from_3_points(*points_2d[idx])
        if center is None or radius is None:
            continue
        if not (min_radius_m <= radius <= max_radius_m):
            n_degenerate_rejected += 1
            continue
        dists = np.abs(np.linalg.norm(points_2d - center, axis=1) - radius)
        inliers = dists < inlier_thresh
        if inliers.sum() > best_count:
            best_count, best_inliers = inliers.sum(), inliers
    if n_degenerate_rejected > 0:
        print(f"  Rejected {n_degenerate_rejected}/{iterations} RANSAC samples as "
              f"physically implausible (radius outside [{min_radius_m}, {max_radius_m}]m)")
    if best_inliers is None or best_count < 10:
        raise RuntimeError(f"RANSAC circle fit failed to find a plausible circle "
                           f"(best inliers: {best_count}/{n}). This likely means the "
                           f"data genuinely doesn't span enough of the circumference "
                           f"to constrain a circle fit at all -- check angular coverage "
                           f"and circle_fit.png.")
    center, radius = least_squares_circle(points_2d[best_inliers])
    if not (min_radius_m <= radius <= max_radius_m):
        raise RuntimeError(f"Least-squares refinement produced an implausible radius "
                           f"({radius:.2f}m) even after RANSAC bounding -- the inlier set "
                           f"itself may be too close to collinear (i.e. too small an arc) "
                           f"for a reliable circle fit. This points to a real coverage "
                           f"problem, not a fixable parameter.")
    return center, radius, best_count / n, best_inliers


def filter_green_points(slice_pts, original_points, original_colors,
                        hue_min=0.20, hue_max=0.45, sat_min=0.15):
    tree = cKDTree(original_points)
    _, idx = tree.query(slice_pts, k=1)
    rgb = original_colors[idx]
    maxc, minc = rgb.max(axis=1), rgb.min(axis=1)
    delta = maxc - minc
    s = np.divide(delta, maxc, out=np.zeros_like(maxc), where=maxc != 0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    h = np.zeros_like(maxc)
    mask = delta > 1e-8
    r_max, g_max, b_max = mask & (maxc == r), mask & (
        maxc == g), mask & (maxc == b)
    h[r_max] = ((g[r_max]-b[r_max])/delta[r_max]) % 6
    h[g_max] = ((b[g_max]-r[g_max])/delta[g_max]) + 2
    h[b_max] = ((r[b_max]-g[b_max])/delta[b_max]) + 4
    h = (h/6) % 1.0
    is_green = (h >= hue_min) & (h <= hue_max) & (s >= sat_min)
    return ~is_green, rgb


def save_circle_fit_plot(points_2d, center, radius, inlier_mask, out_path, tree_id):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(points_2d[~inlier_mask, 0], points_2d[~inlier_mask, 1], c="lightgray", s=3,
               label=f"outliers ({(~inlier_mask).sum()})")
    ax.scatter(points_2d[inlier_mask, 0], points_2d[inlier_mask, 1], c="green", s=3,
               label=f"inliers ({inlier_mask.sum()})")
    ax.add_patch(plt.Circle(center, radius,
                 fill=False, color="red", linewidth=2))
    ax.scatter(*center, c="red", marker="+", s=100)
    ax.set_aspect("equal")
    ax.set_title(f"{tree_id}: RANSAC circle fit (DBH = {2*radius*100:.1f}cm)")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    pcd = o3d.io.read_point_cloud(args.cloud_path)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    print(f"Loaded manually-cropped cloud: {len(points)} points"
          + (" (with color)" if colors is not None else " (NO COLOR)"))

    print("Running CSF ground filtering...")
    ground_idx, nonground_idx = run_csf(
        points, args.csf_cloth_resolution, args.csf_rigidness)
    ground_pts = points[ground_idx]
    trunk_pts = points[nonground_idx]
    print(f"Ground: {len(ground_pts)}  Trunk (non-ground): {len(trunk_pts)}")

    false_ground_mask = ground_pts[:, 2] > args.ground_sanity_max_z
    if false_ground_mask.sum() > 0:
        print(f"CSF sanity correction: reclassifying {false_ground_mask.sum()} points "
              f"back to trunk (Z > {args.ground_sanity_max_z}m).")
        trunk_pts = np.vstack([trunk_pts, ground_pts[false_ground_mask]])
        ground_pts = ground_pts[~false_ground_mask]

    ground_z = 0.0  # trust the global alignment directly -- no auto-crop/clustering to second-guess it
    target_z = ground_z + args.breast_height_m
    slice_mask = np.abs(trunk_pts[:, 2] - target_z) < args.slice_halfwidth_m
    slice_pts = trunk_pts[slice_mask]
    print(
        f"Breast-height slice ({target_z:.3f}m +/- {args.slice_halfwidth_m}m): {len(slice_pts)} points")
    if len(slice_pts) < 30:
        rel = trunk_pts[:, 2] - ground_z
        print(f"Trunk height range: {rel.min():.2f}m to {rel.max():.2f}m")
        raise RuntimeError("Too few points in breast-height slice. Check your manual crop "
                           "actually includes the 1.3m height region.")

    if args.filter_green_points and colors is not None:
        keep_mask, slice_colors = filter_green_points(
            slice_pts, points, colors)
        n_filtered = (~keep_mask).sum()
        print(
            f"Filtered {n_filtered}/{len(slice_pts)} likely green foliage points.")
        if n_filtered > 0:
            slice_pts = slice_pts[keep_mask]

    if args.use_pca_axis:
        # Restrict PCA to a local band near breast height, NOT the whole trunk_pts
        # (which includes the crown if you did a generous manual crop) -- PCA over
        # trunk+branches+canopy gets skewed by canopy asymmetry, tilting the axis
        # away from the true stem direction and causing the breast-height circle
        # to project as a foreshortened ellipse (undersized RANSAC fit).
        band_mask = np.abs(trunk_pts[:, 2] -
                           target_z) < args.pca_band_halfwidth_m
        pca_pts = trunk_pts[band_mask]
        if len(pca_pts) < 100:
            print(
                "WARNING: too few points in local PCA band, falling back to global Z axis.")
            axis = np.array([0.0, 0.0, 1.0])
        else:
            centered = pca_pts - pca_pts.mean(axis=0)
            eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
            axis = eigvecs[:, np.argmax(eigvals)]
            if axis[2] < 0:
                axis = -axis
            tilt_deg = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
            print(f"Local PCA axis tilt from vertical: {tilt_deg:.1f} degrees")
    else:
        # Trust the gravity alignment already done (04b_align_gravity.py) --
        # for a normal upright tree this is more robust than PCA, which is
        # vulnerable to being skewed by an asymmetric crown if one was included
        # in the manual crop.
        axis = np.array([0.0, 0.0, 1.0])

    arbitrary = np.array([1.0, 0, 0]) if abs(
        axis[0]) < 0.9 else np.array([0, 1.0, 0])
    x_axis = np.cross(axis, arbitrary)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(axis, x_axis)
    centered_slice = slice_pts - slice_pts.mean(axis=0)
    points_2d = np.column_stack(
        [centered_slice @ x_axis, centered_slice @ y_axis])

    print("Fitting circle...")
    center_2d, radius, inlier_ratio, inlier_mask = fit_circle_ransac(
        points_2d, args.ransac_iterations, args.ransac_inlier_thresh_m
    )
    dbh_m = 2 * radius

    # Angular coverage check: fitting a circle to a partial arc systematically
    # underestimates radius (a shallow arc looks almost as good a fit to a
    # smaller circle as to the true larger one). This is a strong candidate
    # explanation if the fit "looks clean" but the DBH is too small.
    rel = points_2d[inlier_mask] - center_2d
    angles = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360
    angles_sorted = np.sort(angles)
    gaps = np.diff(np.concatenate([angles_sorted, [angles_sorted[0] + 360]]))
    largest_gap = gaps.max()
    coverage_deg = 360 - largest_gap
    print(f"\nAngular coverage of inlier points: ~{coverage_deg:.0f} degrees of 360 "
          f"(largest single gap: {largest_gap:.0f} degrees)")
    if coverage_deg < 240:
        print(">> LOW ANGULAR COVERAGE -- this is a strong candidate explanation for an "
              "undersized DBH, independent of any scale issue. Circle fitting from a "
              "partial arc systematically underestimates radius. Check "
              "circle_fit.png -- if inlier points cluster on one side rather than "
              "surrounding the center, this is likely the real problem: incomplete "
              "circumferential coverage during capture (occlusion by bush/bike/ferns, "
              "or the loop simply didn't get all the way around).")
    else:
        print(">> Reasonable angular coverage -- arc-bias is less likely to be the "
              "main issue here.")

    print(f"\n=== Result: {args.tree_id} ===")
    print(f"DBH: {dbh_m*100:.2f} cm")
    print(f"RANSAC inlier ratio: {inlier_ratio:.2%} "
          f"({'looks solid' if inlier_ratio > 0.7 else 'LOW -- inspect before trusting'})")

    if args.save_diagnostics:
        diag_dir = Path(args.cloud_path).parent / \
            f"diagnostics_{args.tree_id}_manual"
        diag_dir.mkdir(exist_ok=True)
        save_circle_fit_plot(points_2d, center_2d, radius, inlier_mask,
                             diag_dir / "circle_fit.png", args.tree_id)
        print(f"Saved: {diag_dir / 'circle_fit.png'}")

    if args.output_csv:
        csv_path = Path(args.output_csv)
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(
                    ["tree_id", "cloud_path", "dbh_cm", "inlier_ratio", "method"])
            writer.writerow([args.tree_id, args.cloud_path, round(dbh_m*100, 2),
                             round(inlier_ratio, 4), "manual_crop"])
        print(f"Appended to {csv_path}")


if __name__ == "__main__":
    main()
