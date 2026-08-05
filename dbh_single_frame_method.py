#!/usr/bin/env python3
"""
DBH via per-frame trunk-edge detection + similar triangles.

Bypasses COLMAP/SfM/scale-recovery entirely. Each RGBD frame's depth is
already metric, so for each frame independently:
  1. Find the trunk's left/right edges at a given image row (breast
     height, if you frame the shot that way -- or just use frames from
     your existing walking loop and rely on aggregation across viewpoints).
  2. Get the average depth across that row segment.
  3. Convert pixel width -> real-world width via similar triangles:
       real_width = (u_right - u_left) * depth / fx

A cylinder's silhouette width from ANY perpendicular viewing angle equals
its true diameter -- so running this across many frames from your
existing walking loop and taking a robust median gives resilience to any
single bad/occluded frame, without needing SfM at all.

Usage:
    python dbh_single_frame_method.py dataset/T05_d455f --tree-id T05 --output-csv results.csv

    Processes every frame in dataset/T05_d455f/rgb + depth, computes a
    per-frame DBH estimate, and reports the robust aggregate.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Per-frame DBH via similar triangles")
    p.add_argument("dataset_dir", help="Stage-1 dataset dir (rgb/, depth/, intrinsics.json)")
    p.add_argument("--tree-id", required=True)
    p.add_argument("--output-csv", default=None)
    p.add_argument("--row-frac", type=float, default=0.5,
                   help="Which row of the image to scan, as a fraction of height "
                        "(0.5 = center row). Frame your shots so the trunk crosses "
                        "roughly this row at breast height, or scan multiple rows "
                        "with --row-frac-range.")
    p.add_argument("--row-frac-range", type=str, default=None,
                   help="Optional 'min,max' range of row fractions to scan per frame "
                        "(e.g. '0.4,0.6'). If omitted, a default band around --row-frac "
                        "is scanned automatically (see --default-band-halfwidth) -- a "
                        "single fixed row is no longer used by default, since scanning "
                        "a band and taking the max is what avoids the underestimation "
                        "bias from off-center rows.")
    p.add_argument("--default-band-halfwidth", type=float, default=0.08,
                   help="Half-width of the default row-scanning band (as a fraction of "
                        "image height) when --row-frac-range isn't set explicitly")
    p.add_argument("--n-rows-scanned", type=int, default=9,
                   help="Number of rows to scan within the band (more = finer search "
                        "for the true silhouette-width maximum, at some extra compute cost)")
    p.add_argument("--depth-window-m", type=float, default=0.15,
                   help="Trunk segment = contiguous pixels within this depth range of "
                        "the row's nearest valid depth (trunk assumed nearest object)")
    p.add_argument("--min-depth-m", type=float, default=0.3)
    p.add_argument("--max-depth-m", type=float, default=4.0)
    p.add_argument("--min-width-px", type=int, default=15,
                   help="Reject segments narrower than this (likely noise, not trunk)")
    p.add_argument("--min-dominance-ratio", type=float, default=0.6,
                   help="Reject a row if the largest contiguous trunk-depth run doesn't "
                        "account for at least this fraction of all near-depth pixels in "
                        "that row -- catches fragmented/speckled depth dropout (common "
                        "with solid-state LiDAR under partial sunlight), where the "
                        "largest single run can be a small sliver, not the true trunk "
                        "width. Lower this if too many valid rows are being rejected.")
    p.add_argument("--max-fragments", type=int, default=4,
                   help="Reject a row if the near-depth pixels split into more than "
                        "this many separate contiguous runs -- another fragmentation "
                        "signal alongside --min-dominance-ratio")
    p.add_argument("--min-dbh-m", type=float, default=0.03)
    p.add_argument("--max-dbh-m", type=float, default=2.0)
    p.add_argument("--save-per-frame-csv", default=None,
                   help="Optionally save every per-frame estimate (for inspecting spread)")
    p.add_argument("--frame-min", type=int, default=None,
                   help="Only use frames with index >= this value -- restrict to the "
                        "level chest-height portion of your loop if your capture "
                        "includes tilt segments (tilted frames measure the trunk at a "
                        "different real height, contaminating spread with genuine taper "
                        "variation rather than noise). Use make_contact_sheet.py to find "
                        "the right range.")
    p.add_argument("--frame-max", type=int, default=None,
                   help="Only use frames with index <= this value")
    p.add_argument("--outlier-mad-multiplier", type=float, default=3.0,
                   help="Exclude frames whose estimate deviates more than this many "
                        "robust-scaled MADs from the median, before reporting final "
                        "stats. Set to 0 to disable outlier rejection entirely.")
    return p.parse_args()


def find_trunk_segment(depth_row, depth_window_m, min_depth_m, max_depth_m, min_width_px,
                        min_dominance_ratio=0.6, max_fragments=4):
    """
    Find the widest contiguous run of pixels near the row's nearest valid depth.

    Also checks for FRAGMENTATION: solid-state LiDAR under partial sunlight
    interference can drop depth validity in a scattered, speckled pattern
    rather than one clean gap -- chopping a genuinely wide trunk surface into
    many small disconnected fragments. Blindly taking "the largest contiguous
    run" in that case can return a small sliver between dropout speckles, not
    the true trunk width (systematically too narrow). Reject the row if:
      - there are too many separate near-depth runs (max_fragments), or
      - the largest run doesn't dominate the total near-depth pixel count
        (min_dominance_ratio) -- i.e. the "trunk" reading is scattered
        across many similar-sized fragments rather than one real surface.
    """
    valid = (depth_row > min_depth_m) & (depth_row < max_depth_m)
    if valid.sum() < min_width_px:
        return None
    nearest = depth_row[valid].min()
    is_trunk = valid & (np.abs(depth_row - nearest) < depth_window_m)

    diffs = np.diff(is_trunk.astype(int))
    starts = np.where(diffs == 1)[0] + 1
    ends = np.where(diffs == -1)[0] + 1
    if is_trunk[0]:
        starts = np.concatenate([[0], starts])
    if is_trunk[-1]:
        ends = np.concatenate([ends, [len(is_trunk)]])
    if len(starts) == 0:
        return None

    run_lengths = ends - starts
    best = np.argmax(run_lengths)
    if run_lengths[best] < min_width_px:
        return None

    # Fragmentation check
    n_fragments = len(run_lengths)
    dominance_ratio = run_lengths[best] / run_lengths.sum()
    if n_fragments > max_fragments or dominance_ratio < min_dominance_ratio:
        return None  # too fragmented to trust -- likely scattered depth dropout,
                      # not a real gap-free trunk surface reading

    u_left, u_right = starts[best], ends[best] - 1
    seg_depth = depth_row[u_left:u_right + 1]
    seg_depth = seg_depth[(seg_depth > min_depth_m) & (seg_depth < max_depth_m)]
    if len(seg_depth) == 0:
        return None
    return u_left, u_right, float(np.median(seg_depth))


def estimate_dbh_for_frame(depth_m, fx, row_fracs, args):
    """
    A horizontal scan line through a cylinder's silhouette can only measure
    <= the true diameter -- only the row passing through the visible
    silhouette's exact vertical center captures the true width; any other
    row cuts a shorter chord. This is a ONE-SIDED bias (never overestimates),
    so across multiple scanned rows, the WIDEST one found is the best
    estimate for this frame -- not the median, which stays biased low.
    """
    h = depth_m.shape[0]
    estimates = []
    for row_frac in row_fracs:
        row_idx = int(row_frac * h)
        depth_row = depth_m[row_idx, :]
        result = find_trunk_segment(depth_row, args.depth_window_m,
                                     args.min_depth_m, args.max_depth_m, args.min_width_px,
                                     min_dominance_ratio=args.min_dominance_ratio,
                                     max_fragments=args.max_fragments)
        if result is None:
            continue
        u_left, u_right, seg_depth = result
        pixel_width = u_right - u_left
        real_width = pixel_width * seg_depth / fx
        if args.min_dbh_m <= real_width <= args.max_dbh_m:
            estimates.append(real_width)
    if not estimates:
        return None
    return float(np.max(estimates))


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    rgb_dir = dataset_dir / "rgb"
    depth_dir = dataset_dir / "depth"

    with open(dataset_dir / "intrinsics.json") as f:
        intr = json.load(f)
    fx = intr["fx"]
    depth_scale = intr["depth_scale_m_per_unit"]

    if args.row_frac_range:
        lo, hi = [float(v) for v in args.row_frac_range.split(",")]
        row_fracs = np.linspace(lo, hi, args.n_rows_scanned)
    else:
        # Default: scan a band around row_frac rather than a single fixed row.
        # A single row can only ever match or underestimate true width (see
        # estimate_dbh_for_frame docstring), so band-scanning + taking the
        # max is the default, not an opt-in.
        half_band = args.default_band_halfwidth
        row_fracs = np.linspace(args.row_frac - half_band, args.row_frac + half_band,
                                 args.n_rows_scanned)

    depth_files = sorted(depth_dir.glob("frame_*.png"))
    if args.frame_min is not None or args.frame_max is not None:
        def in_range(p):
            try:
                idx = int(p.stem.split("_")[-1])
            except ValueError:
                return True
            if args.frame_min is not None and idx < args.frame_min:
                return False
            if args.frame_max is not None and idx > args.frame_max:
                return False
            return True
        n_before = len(depth_files)
        depth_files = [f for f in depth_files if in_range(f)]
        print(f"Frame range filter [{args.frame_min}, {args.frame_max}]: "
              f"{n_before} -> {len(depth_files)} frames")
    print(f"Processing {len(depth_files)} frames...")

    per_frame_results = []
    for depth_path in depth_files:
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth_m = depth_raw.astype(np.float32) * depth_scale
        dbh = estimate_dbh_for_frame(depth_m, fx, row_fracs, args)
        if dbh is not None:
            per_frame_results.append((depth_path.stem, dbh))

    print(f"Got valid estimates from {len(per_frame_results)}/{len(depth_files)} frames.")
    if len(per_frame_results) < 5:
        raise RuntimeError("Too few valid per-frame estimates -- check row-frac framing, "
                            "or that the trunk is actually the nearest object in most "
                            "frames (occlusion by something closer will break this).")

    dbh_values = np.array([v for _, v in per_frame_results])
    frame_names = [n for n, _ in per_frame_results]

    # Initial (raw) stats, before any outlier rejection
    raw_median = float(np.median(dbh_values))
    raw_mad = float(np.median(np.abs(dbh_values - raw_median)))

    if args.outlier_mad_multiplier > 0 and raw_mad > 0:
        # Robust-scaled MAD (1.4826x factor makes it comparable to std dev
        # for normally-distributed data) as the outlier threshold
        robust_sigma = 1.4826 * raw_mad
        deviations = np.abs(dbh_values - raw_median)
        is_outlier = deviations > (args.outlier_mad_multiplier * robust_sigma)
        n_outliers = is_outlier.sum()

        if n_outliers > 0:
            print(f"\nOutlier rejection: {n_outliers}/{len(dbh_values)} frames excluded "
                  f"(beyond {args.outlier_mad_multiplier}x robust-MAD from median):")
            for name, val, outlier in zip(frame_names, dbh_values, is_outlier):
                if outlier:
                    print(f"  {name}: {val*100:.2f} cm  (raw median: {raw_median*100:.2f} cm)")

        dbh_values_clean = dbh_values[~is_outlier]
        frame_names_clean = [n for n, o in zip(frame_names, is_outlier) if not o]
    else:
        dbh_values_clean = dbh_values
        frame_names_clean = frame_names
        n_outliers = 0

    median_dbh = float(np.median(dbh_values_clean))
    mad = float(np.median(np.abs(dbh_values_clean - median_dbh)))
    p25, p75 = np.percentile(dbh_values_clean, [25, 75])

    print(f"\n=== Result: {args.tree_id} (single-frame method) ===")
    if n_outliers > 0:
        print(f"Raw (unfiltered): median {raw_median*100:.2f} cm, MAD {raw_mad*100:.2f} cm, "
              f"N={len(dbh_values)}")
        print(f"After outlier rejection ({n_outliers} excluded):")
    print(f"Median DBH: {median_dbh*100:.2f} cm")
    print(f"MAD: {mad*100:.2f} cm  |  IQR: [{p25*100:.2f}, {p75*100:.2f}] cm")
    print(f"N frames used: {len(dbh_values_clean)}")
    if mad / median_dbh > 0.15:
        print("WARNING: high spread remains even after outlier rejection -- this suggests "
              "genuine, widespread noise/inconsistency (not just a few bad frames), worth "
              "investigating rather than just filtering further (e.g. check row-frac "
              "framing, or whether the trunk assumption -- nearest object in frame -- "
              "holds for most of your loop).")

    if args.save_per_frame_csv:
        with open(args.save_per_frame_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "dbh_m", "excluded_as_outlier"])
            outlier_set = set(frame_names) - set(frame_names_clean)
            for name, val in per_frame_results:
                writer.writerow([name, val, name in outlier_set])
        print(f"Saved per-frame estimates (with outlier flag): {args.save_per_frame_csv}")

    if args.output_csv:
        csv_path = Path(args.output_csv)
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["tree_id", "dataset_dir", "dbh_cm", "mad_cm",
                                  "n_frames", "method"])
            writer.writerow([args.tree_id, str(dataset_dir), round(median_dbh*100, 2),
                              round(mad*100, 2), len(dbh_values_clean), "single_frame_triangles"])
        print(f"Appended to {csv_path}")


if __name__ == "__main__":
    main()
