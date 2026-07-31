#!/usr/bin/env python3
"""
Stage 2: Run COLMAP sparse reconstruction (SfM) on the extracted RGB frames.

Uses the known RealSense intrinsics (saved in stage 1) as a fixed camera
model instead of letting COLMAP estimate focal length from scratch --
this is more reliable given we actually know the calibration.

Uses exhaustive matching (robust for a single walking loop with modest
frame counts) rather than sequential+vocab-tree, to avoid needing a
vocab tree file. If you have >800 frames this will get slow -- see the
note at the bottom of this file for switching to sequential matching.

Requires the `colmap` binary on PATH.

Usage:
    python 02_run_colmap_sfm.py dataset/T01_d455f
"""

import argparse
import json
import subprocess
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description="Run COLMAP SfM on extracted frames")
    p.add_argument("dataset_dir", help="Directory containing rgb/, depth/, intrinsics.json "
                   "(output of stage 1)")
    p.add_argument("--gpu", action="store_true",
                   help="Use GPU for feature extraction/matching")
    return p.parse_args()


def run(cmd):
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return result


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    rgb_dir = dataset_dir / "rgb"
    db_path = dataset_dir / "database.db"
    sparse_dir = dataset_dir / "sparse"
    sparse_dir.mkdir(exist_ok=True)

    with open(dataset_dir / "intrinsics.json") as f:
        intr = json.load(f)
    camera_params = f"{intr['fx']},{intr['fy']},{intr['cx']},{intr['cy']}"

    if db_path.exists():
        db_path.unlink()  # colmap errors if the database already has entries

    gpu_flag = "1" if args.gpu else "0"

    print("Step 1/3: Feature extraction")
    run([
        "colmap", "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(rgb_dir),
        "--ImageReader.camera_model", "PINHOLE",
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_params", camera_params,
        # "--SiftExtraction.use_gpu", gpu_flag,
        "--FeatureExtraction.use_gpu", gpu_flag,
    ])

    print("Step 2/3: Feature matching (exhaustive)")
    run([
        "colmap", "exhaustive_matcher",
        "--database_path", str(db_path),
        # "--SiftMatching.use_gpu", gpu_flag,
        "--FeatureMatching.use_gpu", gpu_flag,
    ])

    print("Step 3/3: Sparse reconstruction (mapper)")
    run([
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(rgb_dir),
        "--output_path", str(sparse_dir),
    ])

    model_dirs = sorted(sparse_dir.glob("*"))
    if not model_dirs:
        raise RuntimeError("COLMAP produced no reconstruction. Check frame overlap/count -- "
                           "this usually means too few frames or insufficient overlap "
                           "(low-texture bark can also cause this).")
    if len(model_dirs) > 1:
        print(f"WARNING: COLMAP produced {len(model_dirs)} disconnected sub-models "
              f"(likely a tracking break mid-loop). Using {model_dirs[0]}, but you "
              f"should inspect the others -- this is a real signal about where "
              f"reconstruction failed, worth noting for your paper.")

    print(f"Sparse model: {model_dirs[0]}")
    print("Next: run 03_recover_scale.py pointing at this model directory.")


if __name__ == "__main__":
    main()

# Note: if you have a large frame count (>800) and exhaustive matching is too
# slow, switch exhaustive_matcher -> sequential_matcher and add:
#   --SequentialMatching.loop_detection 1
#   --SequentialMatching.vocab_tree_path <path to a vocab tree file>
# Vocab tree files are downloadable from the COLMAP project page.
