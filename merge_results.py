#!/usr/bin/env python3
"""
Merge any number of raw result CSVs into one correctly-schematized
combined_results.csv for make_paper_figures.py.

Each source file is labeled explicitly with --result-file PATH:METHOD:VARIANT,
so this handles any combination of fallbacks (e.g. a tree that needed BOTH
the sparse-SfM fallback AND manual cropping) without needing a fixed set of
flags for every possible combination.

Expects tree_id in each source CSV to be RESULT_ID format ("T07_d455f"),
matching run_pipeline.sh's convention -- sensor is parsed out of this, not
a separate column in any raw source.

Ground truth (tape-measured actual_cm) is NOT produced by any pipeline
script -- maintain it yourself as a simple CSV:
    tree_id,actual_cm
    T02,25.08
    T04,25.08
    T06,34.88
(base tree_id only, no sensor suffix -- one physical tree, ground truth
doesn't depend on which sensor measured it)

Usage:
    python merge_results.py --ground-truth ground_truth.csv \\
        --result-file results_automated.csv:reconstruction:automated \\
        --result-file results_manual.csv:reconstruction:manual \\
        --result-file results_automated_sparse.csv:reconstruction:automated_sparse \\
        --result-file results_manual_sparse.csv:reconstruction:manual_sparse \\
        --result-file results_singleframe.csv:single_frame_triangles:automated \\
        --out combined_results.csv

    (run_pipeline.sh's VARIANT naming -- automated / manual / automated_sparse
    / manual_sparse -- matches directly, so you can usually just copy its
    printed filenames straight into these flags.)
"""

import argparse
from pathlib import Path

import pandas as pd

KNOWN_SENSORS = ["d455f", "l515", "oakd"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Merge pipeline result CSVs into paper-ready format")
    p.add_argument("--ground-truth", required=True,
                   help="CSV with columns: tree_id, actual_cm (base tree_id, no sensor suffix)")
    p.add_argument("--result-file", action="append", default=[], dest="result_files",
                   metavar="PATH:METHOD:VARIANT",
                   help="Repeatable. Each occurrence is one source CSV, explicitly labeled. "
                        "METHOD is typically 'reconstruction' or 'single_frame_triangles'. "
                        "VARIANT describes the pipeline path (e.g. 'automated', 'manual', "
                        "'automated_sparse', 'manual_sparse', or any other label you used).")
    p.add_argument("--out", default="combined_results.csv")
    return p.parse_args()


def parse_result_file_spec(spec):
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"--result-file expects PATH:METHOD:VARIANT (3 parts separated by "
                         f"':'), got {len(parts)} parts in '{spec}'")
    path, method, variant = parts
    return path, method, variant


def split_result_id(result_id):
    """'T07_d455f' -> ('T07', 'd455f'). Raises if no known sensor suffix found."""
    for sensor in KNOWN_SENSORS:
        suffix = f"_{sensor}"
        if result_id.endswith(suffix):
            return result_id[: -len(suffix)], sensor
    raise ValueError(f"Could not parse sensor from tree_id '{result_id}' -- expected it to "
                     f"end with one of {KNOWN_SENSORS} (RESULT_ID convention from "
                     f"run_pipeline.sh). Fix the source CSV or add the sensor to "
                     f"KNOWN_SENSORS in this script.")


def load_result_file(path, method, variant):
    df = pd.read_csv(path)
    if "dbh_cm" not in df.columns or "tree_id" not in df.columns:
        raise RuntimeError(f"{path}: expected columns 'tree_id' and 'dbh_cm', "
                           f"got {list(df.columns)}")
    out = pd.DataFrame({
        "tree_id": df["tree_id"],
        "estimated_cm": df["dbh_cm"],
        "method": method,
        "pipeline_variant": variant,
    })
    return out


def main():
    args = parse_args()

    if not args.result_files:
        raise RuntimeError("No --result-file provided -- need at least one.")

    ground_truth = pd.read_csv(args.ground_truth)
    if "tree_id" not in ground_truth.columns or "actual_cm" not in ground_truth.columns:
        raise RuntimeError(
            "--ground-truth CSV must have columns: tree_id, actual_cm")

    parts = []
    for spec in args.result_files:
        path, method, variant = parse_result_file_spec(spec)
        loaded = load_result_file(path, method, variant)
        print(
            f"Loaded {len(loaded)} rows from {path} (method={method}, variant={variant})")
        parts.append(loaded)

    combined = pd.concat(parts, ignore_index=True)

    parsed = combined["tree_id"].apply(split_result_id)
    combined["base_tree_id"] = [p[0] for p in parsed]
    combined["sensor"] = [p[1] for p in parsed]

    combined = combined.merge(
        ground_truth[["tree_id", "actual_cm"]],
        left_on="base_tree_id", right_on="tree_id", how="left", suffixes=("", "_gt")
    )

    missing_gt = combined[combined["actual_cm"].isna()]
    if len(missing_gt) > 0:
        print(f"\nWARNING: {len(missing_gt)} rows have no matching ground truth "
              f"(check these tree_ids are in --ground-truth):")
        print(missing_gt[["base_tree_id", "sensor", "method",
              "pipeline_variant"]].drop_duplicates())

    dupe_check = combined.groupby(["base_tree_id", "sensor", "method"])[
        "pipeline_variant"].nunique()
    multi_variant = dupe_check[dupe_check > 1]
    if len(multi_variant) > 0:
        print(f"\nNOTE: {len(multi_variant)} (tree, sensor, method) combinations appear under "
              f"more than one pipeline_variant -- both will be kept as separate rows:")
        print(multi_variant)

    combined = combined.rename(columns={"base_tree_id": "tree_id_final"})
    output = combined[["tree_id_final", "sensor", "method", "pipeline_variant",
                       "actual_cm", "estimated_cm"]].rename(
        columns={"tree_id_final": "tree_id"}
    )

    output.to_csv(args.out, index=False)
    print(f"\nSaved {len(output)} rows to {args.out}")
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
