#!/usr/bin/env python3
"""
Diagnostic: check a single depth PNG for validity and produce a viewable
colorized version.

Usage:
    python check_depth_frame.py dataset/T01_d455f/depth/frame_00010.png \\
        --depth-scale 0.001
"""

import argparse
import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("depth_png", help="Path to a raw depth PNG")
    p.add_argument("--depth-scale", type=float, default=0.001,
                   help="Meters per raw unit -- check intrinsics.json's "
                        "depth_scale_m_per_unit for the correct value")
    p.add_argument("--max-depth-m", type=float, default=8.0)
    p.add_argument("--out", default="depth_check_colorized.png")
    return p.parse_args()


def main():
    args = parse_args()
    raw = cv2.imread(args.depth_png, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Could not read {args.depth_png}")

    print(f"dtype: {raw.dtype}, shape: {raw.shape}")
    print(f"raw min/max: {raw.min()} / {raw.max()}")

    depth_m = raw.astype(np.float32) * args.depth_scale
    valid = (depth_m > 0) & (depth_m < args.max_depth_m)
    valid_pct = 100 * valid.sum() / valid.size

    print(f"depth range (valid pixels): {depth_m[valid].min():.3f}m - {depth_m[valid].max():.3f}m"
          if valid.any() else "NO VALID PIXELS FOUND")
    print(f"valid pixel coverage: {valid_pct:.1f}%")

    if valid_pct < 30:
        print("\n>> LOW COVERAGE: this looks like a real capture problem, not just a "
              "display issue. Likely causes: sunlight washing out the IR pattern, "
              "specular bark, or the sensor was out of effective range for this scene.")
    elif valid_pct > 70:
        print("\n>> Coverage looks healthy -- the earlier 'all black' impression was "
              "almost certainly just a raw-16-bit display issue, not a real problem.")
    else:
        print("\n>> Moderate coverage -- worth checking the colorized output below "
              "to see where the gaps are (edges? specific regions of the trunk?).")

    # Normalize valid range to 0-255 and apply a colormap for a real visualization
    display = np.zeros_like(depth_m, dtype=np.uint8)
    if valid.any():
        d_min, d_max = depth_m[valid].min(), depth_m[valid].max()
        norm = np.clip((depth_m - d_min) / (d_max - d_min + 1e-6), 0, 1)
        display = (norm * 255).astype(np.uint8)
        display[~valid] = 0
    colorized = cv2.applyColorMap(display, cv2.COLORMAP_JET)
    colorized[~valid] = (0, 0, 0)
    cv2.imwrite(args.out, colorized)
    print(f"\nSaved colorized visualization: {args.out}")


if __name__ == "__main__":
    main()
