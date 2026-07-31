#!/usr/bin/env python3
"""
Check an RGB frame for overexposure (clipped highlights).

Usage:
    python check_exposure.py dataset/T02_d455f/rgb/frame_00010.png
"""

import argparse
import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("rgb_png")
    p.add_argument("--clip-threshold", type=int, default=250,
                   help="Pixel value above this counts as 'clipped'")
    return p.parse_args()


def main():
    args = parse_args()
    img = cv2.imread(args.rgb_png)
    if img is None:
        raise RuntimeError(f"Could not read {args.rgb_png}")

    for i, name in enumerate(["Blue", "Green", "Red"]):
        channel = img[:, :, i]
        clipped_pct = 100 * np.sum(channel >= args.clip_threshold) / channel.size
        mean_val = channel.mean()
        print(f"{name}: mean={mean_val:.1f}, clipped(>={args.clip_threshold})={clipped_pct:.2f}%")

    overall_clipped = 100 * np.sum(np.any(img >= args.clip_threshold, axis=2)) / (img.shape[0] * img.shape[1])
    print(f"\nOverall: {overall_clipped:.2f}% of pixels have at least one clipped channel")
    if overall_clipped > 5:
        print(">> Meaningful overexposure detected -- worth lowering exposure lock target "
              "for future captures.")
    else:
        print(">> Exposure looks reasonable -- unlikely to be a major contributing factor.")


if __name__ == "__main__":
    main()
