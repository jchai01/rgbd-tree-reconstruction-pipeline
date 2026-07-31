#!/usr/bin/env python3
"""
Diagnostic: does any data exist near the trunk base at all?

Bypasses CSF/DBSCAN/cropping entirely -- just looks at raw point density
by height, in a small radius around a given (x,y) location, on the
already-aligned cloud (where ground = Z=0). This answers the core
question: is the missing low-trunk data a capture gap, or a downstream
processing bug?

Usage:
    python check_trunk_coverage.py dataset/T02_d455f/fused_cloud_aligned.ply \\
        --center-xy 0.256,2.877 --radius 0.5
"""

import argparse
import numpy as np
import open3d as o3d


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("cloud_path")
    p.add_argument("--center-xy", required=True, help="'x,y' -- use the auto-detected "
                                                        "trunk center from your last run")
    p.add_argument("--radius", type=float, default=0.5,
                   help="Small radius so we're only looking right at the trunk, "
                        "not the whole cropped neighborhood")
    p.add_argument("--z-min", type=float, default=-0.5)
    p.add_argument("--z-max", type=float, default=3.0)
    return p.parse_args()


def main():
    args = parse_args()
    center = np.array([float(v) for v in args.center_xy.split(",")])

    pcd = o3d.io.read_point_cloud(args.cloud_path)
    points = np.asarray(pcd.points)
    print(f"Loaded {len(points)} total points.")

    dists = np.linalg.norm(points[:, :2] - center, axis=1)
    near = points[(dists < args.radius) & (points[:, 2] > args.z_min) & (points[:, 2] < args.z_max)]
    print(f"Points within {args.radius}m of ({center[0]:.2f}, {center[1]:.2f}): {len(near)}")

    if len(near) == 0:
        print("\nNO POINTS AT ALL near this location -- the auto-detected center itself "
              "may be wrong. Try a few different --center-xy guesses, or inspect the "
              "cloud visually in CloudCompare to find the real trunk location.")
        return

    hist_counts, hist_edges = np.histogram(near[:, 2], bins=20, range=(args.z_min, args.z_max))
    print(f"\nHeight distribution within {args.radius}m of trunk center "
          f"(this is RAW data, no clustering/cropping applied):")
    for count, lo, hi in zip(hist_counts, hist_edges[:-1], hist_edges[1:]):
        bar = "#" * int(50 * count / max(hist_counts.max(), 1))
        marker = " <- breast height (1.3m)" if lo <= 1.3 <= hi else ""
        print(f"  {lo:5.2f}-{hi:5.2f}m: {count:6d} {bar}{marker}")

    low_band = near[(near[:, 2] > 0.5) & (near[:, 2] < 1.6)]
    print(f"\nPoints specifically in 0.5-1.6m band (should contain breast height): {len(low_band)}")
    if len(low_band) < 100:
        print(">> This confirms a real coverage gap at the trunk base -- not a processing "
              "bug. Likely cause: occlusion (undergrowth/bush blocking the lower trunk), "
              "or the capture loop's effective viewing height was higher than intended.")
    else:
        print(">> Data exists here -- the gap seen in stage 5 is a clustering/cropping bug, "
              "not a capture problem. Worth revisiting DBSCAN eps/min_points, since a "
              "connectivity gap could be splitting one trunk into disconnected clusters.")


if __name__ == "__main__":
    main()
