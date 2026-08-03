#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# RGBD Tree DBH Pipeline Driver
# ============================================================
# Usage:
#   ./run_pipeline.sh <db3_file> <tree_id> [output_dir]
#
# Example:
#   ./run_pipeline.sh captures/T05_d455f_20260731.db3 T05
#
# Runs stages 1-4b automatically, then PAUSES for you to manually
# crop the trunk in CloudCompare (stage 5's auto-crop has been
# unreliable -- see session notes), then runs 5b to finish.
#
# Defaults below reflect values tuned during T02/T04 debugging this
# session -- adjust if your captures differ significantly.
# ============================================================

DB3_FILE="${1:?Usage: $0 <db3_file> <tree_id> [output_dir]}"
TREE_ID="${2:?Usage: $0 <db3_file> <tree_id> [output_dir]}"
OUTPUT_DIR="${3:-dataset/${TREE_ID}_d455f}"

# --- Tunables (override via environment variables if needed) ---
EXTRACT_INTERVAL="${EXTRACT_INTERVAL:-0.5}"
BLUR_THRESH="${BLUR_THRESH:-100}"
COLMAP_GPU="${COLMAP_GPU:-}"      # set to "--gpu" to enable
MAX_DEPTH_M="${MAX_DEPTH_M:-3.0}" # tuned this session: 2.5 too tight, 8.0 too noisy
VOXEL_SIZE="${VOXEL_SIZE:-0.005}"
RESULTS_CSV="${RESULTS_CSV:-results.csv}"

echo "=================================================="
echo " Pipeline run: ${TREE_ID}"
echo " Input:  ${DB3_FILE}"
echo " Output: ${OUTPUT_DIR}"
echo " max-depth-m: ${MAX_DEPTH_M}"
echo "=================================================="

echo ""
echo "--- Stage 1: Extract frames ---"
python 01_extract_frames.py "${DB3_FILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --interval "${EXTRACT_INTERVAL}" \
  --blur-thresh "${BLUR_THRESH}"

echo ""
echo "--- Stage 2: COLMAP SfM ---"
python 02_run_colmap_sfm.py "${OUTPUT_DIR}" ${COLMAP_GPU}

SPARSE_MODEL=$(find "${OUTPUT_DIR}/sparse" -mindepth 1 -maxdepth 1 -type d | sort | head -n 1)
if [ -z "${SPARSE_MODEL}" ]; then
  echo "ERROR: no sparse model found in ${OUTPUT_DIR}/sparse -- COLMAP reconstruction failed."
  exit 1
fi
echo "Using sparse model: ${SPARSE_MODEL}"

echo ""
echo "--- Stage 3: Recover metric scale ---"
python 03_recover_scale.py "${SPARSE_MODEL}" "${OUTPUT_DIR}"

echo ""
echo "--- Stage 4: Fuse dense point cloud (TSDF) ---"
python 04_fuse_dense_pointcloud.py "${OUTPUT_DIR}" --max-depth-m "${MAX_DEPTH_M}" --voxel-size "${VOXEL_SIZE}"

echo ""
echo "--- Stage 4b: Align to gravity ---"
python 04b_align_gravity.py "${OUTPUT_DIR}/fused_cloud.ply"

ALIGNED_CLOUD="${OUTPUT_DIR}/fused_cloud_aligned.ply"

echo ""
echo "=================================================="
echo " MANUAL STEP REQUIRED"
echo "=================================================="
echo " 1. Open this file in CloudCompare:"
echo "      ${ALIGNED_CLOUD}"
echo " 2. Select just the target tree (trunk + crown + some"
echo "    surrounding ground). Exclude neighboring trees,"
echo "    bushes, bikes, or other obstructions."
echo " 3. Export the selection as:"
echo "      ${OUTPUT_DIR}/${TREE_ID}_trunk_manual.ply"
echo ""
read -rp "Press Enter once you've saved the manual crop file to continue..."

MANUAL_CROP="${OUTPUT_DIR}/${TREE_ID}_trunk_manual.ply"
if [ ! -f "${MANUAL_CROP}" ]; then
  echo "ERROR: expected file not found: ${MANUAL_CROP}"
  echo "Save your CloudCompare export to exactly this path and rerun, or run"
  echo "05b_dbh_from_manual_crop.py manually pointing at wherever you saved it."
  exit 1
fi

echo ""
echo "--- Stage 5b: CSF + RANSAC DBH from manual crop ---"
python 05b_dbh_from_manual_crop.py "${MANUAL_CROP}" \
  --tree-id "${TREE_ID}" \
  --output-csv "${RESULTS_CSV}"

echo ""
echo "=================================================="
echo " Done. Result appended to ${RESULTS_CSV}"
echo " Diagnostics: ${OUTPUT_DIR}/diagnostics_${TREE_ID}_manual/"
echo "=================================================="
