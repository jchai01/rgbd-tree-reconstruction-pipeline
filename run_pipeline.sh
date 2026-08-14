#!/usr/bin/env bash
#SBATCH --job-name=tree-dbh-pipeline
#SBATCH --partition=crtai5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Tune the SBATCH directives above for your actual allocation/queue policy --
# these are reasonable starting defaults for the crtai5 partition (L40S
# GPUs), not guaranteed to match your account's limits.
#
# ============================================================
# RGBD Tree DBH Pipeline Driver -- fully automated, Slurm-ready
# ============================================================
# Usage (direct):
#   ./run_pipeline.sh <capture_file> <tree_id> [options]
#
# Usage (Slurm):
#   sbatch run_pipeline.sh <capture_file> <tree_id> [options]
#
# Examples:
#   ./run_pipeline.sh captures/T07_d455f.db3 T07 --sensor d455f
#   ./run_pipeline.sh captures/T07_l515.bag T07 --sensor l515
#   ./run_pipeline.sh captures/T07_d455f.db3 T07 --start-stage 4
#   sbatch run_pipeline.sh captures/T07_d455f.db3 T07 --no-gpu
#
#   OAK-D (capture separately first, then run this starting at Stage 2):
#     python record_oakd.py --tree-id T07 --output-dir dataset/T07_oakd
#     ./run_pipeline.sh - T07 --sensor oakd
#   (the "-" placeholder is required for positional argument parsing but is
#   unused for OAK-D -- there's no raw capture file to point at, since
#   record_oakd.py already writes rgb/depth/intrinsics.json directly)
#
# By default this runs fully unattended (stages 1-5, automated crop/cluster
# selection in stage 5). Pass --manual-crop to fall back to the manual
# CloudCompare crop + 05b for trees where auto-crop struggles (bush/bike/
# neighboring tree confusion) -- this reintroduces a pause, so don't use it
# under sbatch unless you're prepared to babysit the job interactively.
#
# SENSOR HANDLING: --sensor {d455f,l515,oakd} (default d455f) controls the
# output folder naming and, for l515, which Python interpreter runs Stage 1
# specifically. L515 recordings need pyrealsense2==2.54.2.5684 to read (see
# session notes -- support was dropped in 2.55+), while everything else in
# this repo uses the regular/newer environment. Only Stage 1 touches
# pyrealsense2 directly, so only Stage 1 needs the separate interpreter --
# stages 2-5 work on plain PNG frames + JSON regardless of source sensor.
# ============================================================

set -euo pipefail

mkdir -p logs

# --- Positional args ---
CAPTURE_FILE="${1:?Usage: $0 <capture_file> <tree_id> [options]}"
TREE_ID="${2:?Usage: $0 <capture_file> <tree_id> [options]}"
shift 2

# --- Defaults (overridable via flags below or environment variables) ---
SENSOR="${SENSOR:-d455f}" # d455f | l515 (oakd later)
OUTPUT_DIR=""             # derived from SENSOR below unless --output-dir given
EXTRACT_INTERVAL="${EXTRACT_INTERVAL:-0.5}"
BLUR_THRESH="${BLUR_THRESH:-100}"
COLMAP_GPU_FLAG="--gpu" # GPU is now the default
MAX_DEPTH_M="${MAX_DEPTH_M:-3.0}"
TSDF_VOXEL_SIZE="${TSDF_VOXEL_SIZE:-0.005}"
SDF_TRUNC="${SDF_TRUNC:-0.02}"
VOXEL_SIZE="${VOXEL_SIZE:-0.005}"
RESULTS_CSV="${RESULTS_CSV:-results.csv}"
START_STAGE="1"
USE_MANUAL_CROP=0
USE_SPARSE_CLOUD=0
CONDA_ENV="${CONDA_ENV:-}"                          # e.g. "tree-pipeline" -- set via env var or --conda-env
L515_PYTHON="${L515_PYTHON:-.venv-l515/bin/python}" # only used for stage 1 when --sensor l515

# --- Parse named options ---
while [[ $# -gt 0 ]]; do
  case "$1" in
  --sensor)
    SENSOR="$2"
    shift 2
    ;;
  --start-stage)
    START_STAGE="$2"
    shift 2
    ;;
  --output-dir)
    OUTPUT_DIR="$2"
    shift 2
    ;;
  --max-depth-m)
    MAX_DEPTH_M="$2"
    shift 2
    ;;
  --tsdf-voxel-size)
    TSDF_VOXEL_SIZE="$2"
    shift 2
    ;;
  --sdf-trunc)
    SDF_TRUNC="$2"
    shift 2
    ;;
  --results-csv)
    RESULTS_CSV="$2"
    shift 2
    ;;
  --manual-crop)
    USE_MANUAL_CROP=1
    shift
    ;;
  --use-sparse-cloud)
    USE_SPARSE_CLOUD=1
    shift
    ;;
  --no-gpu)
    COLMAP_GPU_FLAG=""
    shift
    ;;
  --gpu)
    COLMAP_GPU_FLAG="--gpu"
    shift
    ;;
  --conda-env)
    CONDA_ENV="$2"
    shift 2
    ;;
  --l515-python)
    L515_PYTHON="$2"
    shift 2
    ;;
  *)
    echo "Unknown option: $1"
    exit 1
    ;;
  esac
done

case "$SENSOR" in
d455f | l515 | oakd) ;;
*)
  echo "ERROR: --sensor must be 'd455f', 'l515', or 'oakd' (got '${SENSOR}')"
  exit 1
  ;;
esac

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="dataset/${TREE_ID}_${SENSOR}"
fi

RESULT_ID="${TREE_ID}_${SENSOR}" # used for CSV rows, so multi-sensor results on the
# same tree don't collide under one ambiguous ID

if [[ "$SENSOR" == "oakd" ]]; then
  if [[ ! -d "$OUTPUT_DIR" || ! -f "${OUTPUT_DIR}/intrinsics.json" ]]; then
    echo "ERROR: --sensor oakd expects ${OUTPUT_DIR} to already contain rgb/, depth/, "
    echo "and intrinsics.json from a prior run of record_oakd.py -- run that first:"
    echo "    python record_oakd.py --tree-id ${TREE_ID} --output-dir ${OUTPUT_DIR}"
    echo "There is no Stage 1 for OAK-D (capture and extraction are combined in "
    echo "record_oakd.py itself); this pipeline starts at Stage 2 for this sensor."
    exit 1
  fi
fi

if [[ "$SENSOR" == "l515" && ! -x "$L515_PYTHON" ]]; then
  echo "ERROR: L515 Python interpreter not found/executable at: ${L515_PYTHON}"
  echo "Set up the environment first (see session notes), or pass --l515-python <path>."
  exit 1
fi

# --- Optional conda/venv activation for Slurm jobs ---
if [[ -n "$CONDA_ENV" ]]; then
  echo "Activating conda environment: ${CONDA_ENV}"
  # Adjust to however your cluster's conda is initialized, e.g.:
  #   module load miniconda3
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
fi

echo "=================================================="
echo " Pipeline run: ${TREE_ID}"
echo " Sensor: ${SENSOR}"
echo " Input:  ${CAPTURE_FILE}"
echo " Output: ${OUTPUT_DIR}"
echo " Starting at stage: ${START_STAGE}"
echo " COLMAP GPU: ${COLMAP_GPU_FLAG:-disabled}"
echo " max-depth-m: ${MAX_DEPTH_M}  tsdf-voxel-size: ${TSDF_VOXEL_SIZE}  sdf-trunc: ${SDF_TRUNC}"
echo " Manual crop: $([ $USE_MANUAL_CROP -eq 1 ] && echo yes || echo no)"
echo " Sparse-cloud mode (skip TSDF fusion): $([ $USE_SPARSE_CLOUD -eq 1 ] && echo yes || echo no)"
echo " Job: ${SLURM_JOB_ID:-not running under Slurm}"
echo "=================================================="

# Stage ordering, used to decide what --start-stage skips
STAGES=("1" "2" "3" "4" "4b" "5")
stage_index() {
  local target="$1"
  for i in "${!STAGES[@]}"; do
    [[ "${STAGES[$i]}" == "$target" ]] && echo "$i" && return
  done
  echo "-1"
}
should_run() {
  local this_stage_idx
  this_stage_idx=$(stage_index "$1")
  local start_idx
  start_idx=$(stage_index "$START_STAGE")
  [[ "$this_stage_idx" -ge "$start_idx" ]]
}

if [[ "$SENSOR" == "oakd" ]]; then
  echo ""
  echo "--- Stage 1: SKIPPED (OAK-D combines capture+extraction in record_oakd.py) ---"
  echo "Using existing frames in ${OUTPUT_DIR}/rgb, ${OUTPUT_DIR}/depth"
elif should_run "1"; then
  echo ""
  echo "--- Stage 1: Extract frames (sensor: ${SENSOR}) ---"
  if [[ "$SENSOR" == "l515" ]]; then
    echo "Using L515-specific interpreter: ${L515_PYTHON}"
    "${L515_PYTHON}" 01_extract_frames.py "${CAPTURE_FILE}" \
      --output-dir "${OUTPUT_DIR}" \
      --interval "${EXTRACT_INTERVAL}" \
      --blur-thresh "${BLUR_THRESH}"
  else
    python 01_extract_frames.py "${CAPTURE_FILE}" \
      --output-dir "${OUTPUT_DIR}" \
      --interval "${EXTRACT_INTERVAL}" \
      --blur-thresh "${BLUR_THRESH}"
  fi
else
  echo "Skipping stage 1 (starting at ${START_STAGE})"
fi

if should_run "2"; then
  echo ""
  echo "--- Stage 2: COLMAP SfM ---"
  python 02_run_colmap_sfm.py "${OUTPUT_DIR}" ${COLMAP_GPU_FLAG}
else
  echo "Skipping stage 2"
fi

SPARSE_MODEL=$(find "${OUTPUT_DIR}/sparse" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | head -n 1)
if [ -z "${SPARSE_MODEL:-}" ]; then
  echo "ERROR: no sparse model found in ${OUTPUT_DIR}/sparse -- run stage 2 first "
  echo "(or check COLMAP actually produced a reconstruction)."
  exit 1
fi
echo "Using sparse model: ${SPARSE_MODEL}"

if should_run "3"; then
  echo ""
  echo "--- Stage 3: Recover metric scale ---"
  python 03_recover_scale.py "${SPARSE_MODEL}" "${OUTPUT_DIR}"
else
  echo "Skipping stage 3"
fi

if should_run "4"; then
  if [ "$USE_SPARSE_CLOUD" -eq 1 ]; then
    echo ""
    echo "--- Stage 4: SKIPPED (--use-sparse-cloud set) ---"
    echo "Using scaled_points3D.ply (sparse SfM) instead of dense TSDF fusion --"
    echo "for captures where depth is too degraded to fuse (e.g. L515 under "
    echo "direct sunlight). Sparse reconstruction never touches per-pixel depth, "
    echo "so it sidesteps that corruption entirely, at the cost of being sparser "
    echo "in general (especially on low-texture bark)."
  else
    echo ""
    echo "--- Stage 4: Fuse dense point cloud (TSDF) ---"
    python 04_fuse_dense_pointcloud.py "${OUTPUT_DIR}" \
      --max-depth-m "${MAX_DEPTH_M}" \
      --tsdf-voxel-size "${TSDF_VOXEL_SIZE}" \
      --sdf-trunc "${SDF_TRUNC}" \
      --voxel-size "${VOXEL_SIZE}"
  fi
else
  echo "Skipping stage 4"
fi

if should_run "4b"; then
  echo ""
  echo "--- Stage 4b: Align to gravity ---"
  if [ "$USE_SPARSE_CLOUD" -eq 1 ]; then
    python 04b_align_gravity.py "${OUTPUT_DIR}/scaled_points3D.ply"
    ALIGNED_CLOUD="${OUTPUT_DIR}/scaled_points3D_aligned.ply"
  else
    python 04b_align_gravity.py "${OUTPUT_DIR}/fused_cloud.ply"
    ALIGNED_CLOUD="${OUTPUT_DIR}/fused_cloud_aligned.ply"
  fi
else
  echo "Skipping stage 4b"
  if [ "$USE_SPARSE_CLOUD" -eq 1 ]; then
    ALIGNED_CLOUD="${OUTPUT_DIR}/scaled_points3D_aligned.ply"
  else
    ALIGNED_CLOUD="${OUTPUT_DIR}/fused_cloud_aligned.ply"
  fi
fi

# Combined variant label from both flags -- this is what actually
# distinguishes processing paths for merge_results.py, and what determines
# whether sparse-data parameter loosening is needed (previously this was
# only wired up for the automated path, missing the manual+sparse
# combination entirely -- a real bug, not just a labeling gap).
if [ "$USE_MANUAL_CROP" -eq 1 ] && [ "$USE_SPARSE_CLOUD" -eq 1 ]; then
  VARIANT="manual_sparse"
elif [ "$USE_MANUAL_CROP" -eq 1 ]; then
  VARIANT="manual"
elif [ "$USE_SPARSE_CLOUD" -eq 1 ]; then
  VARIANT="automated_sparse"
else
  VARIANT="automated"
fi
VARIANT_RESULTS_CSV="${RESULTS_CSV%.csv}_${VARIANT}.csv"

if should_run "5"; then
  if [ "$USE_MANUAL_CROP" -eq 1 ]; then
    echo ""
    echo "=================================================="
    echo " MANUAL STEP REQUIRED (--manual-crop was set)"
    echo "=================================================="
    echo " 1. Open this file in CloudCompare:"
    echo "      ${ALIGNED_CLOUD}"
    echo " 2. Select just the target tree. Exclude neighboring trees,"
    echo "    bushes, bikes, or other obstructions."
    echo " 3. Export the selection as:"
    echo "      ${OUTPUT_DIR}/${TREE_ID}_trunk_manual.ply"
    echo ""
    read -rp "Press Enter once you've saved the manual crop file to continue..."

    MANUAL_CROP="${OUTPUT_DIR}/${TREE_ID}_trunk_manual.ply"
    if [ ! -f "${MANUAL_CROP}" ]; then
      echo "ERROR: expected file not found: ${MANUAL_CROP}"
      exit 1
    fi

    echo ""
    echo "--- Stage 5b: CSF + RANSAC DBH from manual crop (variant: ${VARIANT}) ---"
    if [ "$USE_SPARSE_CLOUD" -eq 1 ]; then
      echo "(also using loosened --slice-halfwidth-m -- the manually-cropped cloud "
      echo "still comes from the sparse SfM fallback, same sparsity as the "
      echo "automated+sparse case, so it needs the same loosening)"
      python 05b_dbh_from_manual_crop.py "${MANUAL_CROP}" \
        --tree-id "${RESULT_ID}" \
        --slice-halfwidth-m 0.1 \
        --output-csv "${VARIANT_RESULTS_CSV}"
    else
      python 05b_dbh_from_manual_crop.py "${MANUAL_CROP}" \
        --tree-id "${RESULT_ID}" \
        --output-csv "${VARIANT_RESULTS_CSV}"
    fi
    echo "(written to ${VARIANT_RESULTS_CSV} -- pass this as a --manual source to "
    echo "merge_results.py, labeled '${VARIANT}')"
  else
    echo ""
    echo "--- Stage 5: CSF + RANSAC DBH (automated crop/cluster selection, "
    echo "variant: ${VARIANT}) ---"
    if [ "$USE_SPARSE_CLOUD" -eq 1 ]; then
      echo "(using loosened DBSCAN/slice params -- sparse SfM cloud has far "
      echo "fewer points than dense TSDF fusion)"
      python 05_csf_ransac_dbh.py "${ALIGNED_CLOUD}" \
        --tree-id "${RESULT_ID}" \
        --dbscan-min-points 10 \
        --slice-halfwidth-m 0.1 \
        --output-csv "${VARIANT_RESULTS_CSV}"
    else
      python 05_csf_ransac_dbh.py "${ALIGNED_CLOUD}" \
        --tree-id "${RESULT_ID}" \
        --output-csv "${VARIANT_RESULTS_CSV}"
    fi
    echo "(written to ${VARIANT_RESULTS_CSV})"
  fi
else
  echo "Skipping stage 5"
fi

echo ""
echo "=================================================="
echo " Done. Variant: ${VARIANT} -> ${VARIANT_RESULTS_CSV} (if stage 5 ran)"
echo " Use merge_results.py to combine across trees/variants for figures."
echo " Diagnostics: ${OUTPUT_DIR}/diagnostics_${RESULT_ID}*/"
echo "=================================================="
