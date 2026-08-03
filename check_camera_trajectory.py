#!/usr/bin/env python3
"""
Sanity check: are consecutive camera positions physically plausible?

If you walked at a normal pace with frames sampled every --interval seconds
(from stage 1), consecutive camera centers should be some sensible fraction
of a meter apart -- not wildly too small or too large. This tests the
scale/extrinsics convention independent of any tree/object geometry.

Usage:
    python check_camera_trajectory.py dataset/T04_d455f/scaled_poses.json
"""

import argparse
import json
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("poses_json")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.poses_json) as f:
        poses = json.load(f)

    # frame_00000, frame_00001, ... sorts correctly
    names = sorted(poses.keys())
    centers = np.array([poses[n]["camera_center_world"] for n in names])

    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    print(f"{len(centers)} camera poses, {len(steps)} consecutive step distances")
    print(f"Step distance: min={steps.min():.3f}m, median={np.median(steps):.3f}m, "
          f"max={steps.max():.3f}m")

    # Rough total path length and implied loop radius (if this was a walking loop)
    total_path = steps.sum()
    print(f"Total path length: {total_path:.2f}m")

    if np.median(steps) < 0.02:
        print("\n>> Median step is very small (<2cm) -- if you were walking at a normal "
              "pace between frames, this suggests everything (poses AND points) is "
              "scaled down by roughly the same factor you're seeing in the tree "
              "measurements. Points to a systematic bug in scale/extrinsics, not noise.")
    elif np.median(steps) > 1.0:
        print("\n>> Median step is unusually large (>1m) for handheld walking pace -- "
              "check for the opposite issue (over-scaling) or a bad pose outlier.")
    else:
        print("\n>> Step distances look like a plausible walking pace -- camera "
              "trajectory scale itself seems fine, which would point the bug toward "
              "the depth-to-COLMAP ratio computation specifically, not the overall "
              "pose scaling.")


if __name__ == "__main__":
    main()
