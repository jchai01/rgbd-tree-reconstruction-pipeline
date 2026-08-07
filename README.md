## Dependencies

```bash
uv pip install pyrealsense2 pycolmap open3d opencv-python cloth-simulation-filter
```

## Setting up L515

- The 2.54.2 is the latest SDK version that supports this camera, newer version dropped support for L515.
- Record as .bag file (due to the older SDK version), as opposed to .db3 file.

```bash
uv venv .venv-l515 --python 3.11
uv pip install --python .venv-l515/bin/python pyrealsense2==2.54.2.5684 opencv-python numpy
```

## Recording:

```bash
python record_d455f.py --tree-id T0X --notes "shaded, oak, morning"

# run L515 with the correct venv
uv run --python .venv-l515/bin/python record_l515.py --tree-id T0X --notes "..."
```

## 3D Reconstruction Pipeline

```bash
# sh script example
./run_pipeline.sh captures/T0X_d455f_20260731.db3 T0X --sensor l515
./run_pipeline.sh captures/T0X_d455f.db3 T07 --sensor d455f --start-stage 4
sbatch run_pipeline.sh captures/T0X_d455f.db3 T0X --sensor l515
sbatch run_pipeline.sh captures/T0X_d455f.db3 T0X --conda-env tree-pipeline --start-stage 1 --sdf-trunc 0.022 --tsdf-voxel-size 0.005 --results-csv results.csv
sbatch run_pipeline.sh captures/T07_l515.bag T07 --sensor l515 --conda-env tree-pipeline --results-csv results.csv

# stages
python 01_extract_frames.py captures/T0X_d455f.db3 --output-dir dataset/T0X_d455f --interval 0.5

python 02_run_colmap_sfm.py dataset/T0X_d455f

python 03_recover_scale.py dataset/T0X_d455f/sparse/0 dataset/T0X_d455f
python 03_recover_scale.py dataset/T0X_d455f/sparse/0 dataset/T0X_d455f --scale-frame-min 0 --scale-frame-max 40 # choose frame to use for scaling

python 04_fuse_dense_pointcloud.py dataset/T0X_d455f
python 04_fuse_dense_pointcloud.py dataset/T0X_d455f --sdf-trunc 0.02 --tsdf-voxel-size 0.005 # adjust value if resulting fused pointcloud is messy
python 04b_align_gravity.py dataset/T0X_d455f/fused_cloud.ply

python 05_csf_ransac_dbh.py dataset/T0X_d455f/fused_cloud_aligned.ply --tree-id T0X --output-csv results.csv
python 05b_dbh_from_manual_crop.py T0X_trunk_manual.ply --tree-id T0X --output-csv results.csv

# helpers
python check_trunk_coverage.py dataset/T0X_d455f/fused_cloud_aligned.ply --center-xy 0.256,2.877
python check_exposure.py dataset/T0X_d455f/rgb/frame_00010.png
python check_camera_trajectory.py dataset/T0X_d455f/scaled_poses.json
python make_contact_sheet.py dataset/T0X_d455f/rgb --every 2 --cols 8 # overview of all extracted frame
python check_scale_drift.py dataset/T0X_d455f/sparse/0 dataset/T0X_d455f --window-size 15
```

## Bypass dense fusing (for bad pointclouds with L515):

```bash
# after stage 3
python 04b_align_gravity.py dataset/T01_l515/scaled_points3D.ply
python 05_csf_ransac_dbh.py dataset/T01_l515/scaled_points3D_aligned.ply --tree-id T01_l515_sparse --output-csv results.csv

python 05_csf_ransac_dbh.py dataset/T01_l515/scaled_points3D_aligned.ply \
    --tree-id T01_l515_sparse \
    --dbscan-min-points 10 \
    --slice-halfwidth-m 0.1 \
    --output-csv results.csv


# Run normal flow first (D455f, or shade-captured L515):
./run_pipeline.sh captures/T08_l515.bag T08 --sensor l515

# Sunlight-degraded L515 (skip TSDF fusion, use sparse SfM instead):
./run_pipeline.sh captures/T08_l515.bag T08 --sensor l515 --use-sparse-cloud

# Sunlight-degraded L515 (skip TSDF fusion, use sparse SfM instead):
./run_pipeline.sh captures/T08_l515.bag T08 --sensor l515 --start-stage 4b --use-sparse-cloud
```

## Single frame method

```bash
python dbh_single_frame_method.py dataset/T0X_d455f --tree-id T0X --output-csv results_singleframe.csv
python dbh_single_frame_method.py dataset/T0X_d455f --tree-id T0X --output-csv results_singleframe.csv --save-per-frame-csv T0X_per_frame.csv

# filter frame example
python dbh_single_frame_method.py dataset/T0X_d455f --tree-id T0X --frame-min 0 --frame-max 45 --output-csv results_singleframe_filtered.csv 
```

## Recording protocol

Start at chest height, standard radius (~1.5-2m) — walk one full loop around the trunk, camera roughly level. This step is enough if you are using a D455F sensor and intend to use the single frame method for processing.

Without stopping, gently tilt upward for a partial loop or two - smooth, gradual tilt change as you continue walking, not an abrupt jump.

Smoothly tilt back down through level and continue downward toward the base — same continuous motion, just changing angle over a few seconds while still walking.

Widen your radius gradually while keeping the downward tilt, transitioning into the larger-radius ground-context loop again.

Finish with the wide-radius ground pass, circling once more at that larger radius with the camera aimed down at the base/surrounding terrain.
