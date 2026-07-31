## Dependencies

```
uv pip install pyrealsense2 pycolmap open3d opencv-python cloth-simulation-filter
```

On Linux, compile librealsense with `-DFORCE_RSUSB_BACKEND=true` to suppose video frame metadata, helping with the exposure calibration. Multi rig setup would be too slow though.

## Pipeline

```bash
# record example
python record.py --tree-id T01 --notes "shaded, oak, morning"

# stages
python 01_extract_frames.py captures/T01_d455f.db3 --output-dir dataset/T01_d455f --interval 0.5
python 02_run_colmap_sfm.py dataset/T01_d455f
python 03_recover_scale.py dataset/T01_d455f/sparse/0 dataset/T01_d455f
python 04_fuse_dense_pointcloud.py dataset/T01_d455f
python 04b_align_gravity.py dataset/T02_d455f/fused_cloud.ply
python 05_csf_ransac_dbh.py dataset/T01_d455f/fused_cloud.ply --tree-id T01 --output-csv results.csv
python 05_csf_ransac_dbh.py dataset/T02_d455f/fused_cloud_aligned.ply --tree-id T02 --output-csv results.csv

# helpers
python check_trunk_coverage.py dataset/T02_d455f/fused_cloud_aligned.ply --center-xy 0.256,2.877
python check_exposure.py dataset/T02_d455f/rgb/frame_00010.png
```

## Recording protocol

Start at chest height, standard radius (~1.5-2m) — walk one full loop around the trunk, camera roughly level.
Without stopping, gently tilt upward for a partial loop or two — smooth, gradual tilt change as you continue walking, not an abrupt jump.
Smoothly tilt back down through level and continue downward toward the base — same continuous motion, just changing angle over a few seconds while still walking.
Widen your radius gradually while keeping the downward tilt, transitioning into the larger-radius ground-context loop — again, gradual change in distance rather than stopping and repositioning.
Finish with the wide-radius ground pass, circling once more at that larger radius with the camera aimed down at the base/surrounding terrain.
