#!/usr/bin/env python3
"""
Generate paper figures from results.csv / results_singleframe.csv.

Produces:
  fig_accuracy_scatter.pdf  -- estimated vs actual DBH, all trees/sensors/
                                methods, with y=x reference and error bands
  fig_error_bars.pdf        -- grouped bar chart of % error by tree/sensor/method

Expects a combined CSV with columns: tree_id, sensor, method, actual_cm,
estimated_cm. If your reconstruction and single-frame results are in
separate CSVs with different column names, merge/rename them into this
format first.

Usage:
    python make_paper_figures.py combined_results.csv --out-dir figures/
"""

import matplotlib.pyplot as plt
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("csv_path", help="Combined results CSV: tree_id, sensor, method, "
                   "actual_cm, estimated_cm")
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--error-band-pct", type=float, default=10.0,
                   help="Shaded error-band width to draw around the y=x line")
    p.add_argument("--log-scale", action="store_true", default=False,
                   help="Log-scale both axes on the scatter plot -- use this if your "
                        "trees span a wide diameter range (e.g. one large tree "
                        "alongside many smaller ones) that otherwise compresses the "
                        "small-diameter cluster into an unreadable clump. Doesn't "
                        "change any data values, only how the axis space is divided.")
    return p.parse_args()


def make_scatter(df, out_path, error_band_pct, log_scale=False):
    # widened to leave room for an external legend
    fig, ax = plt.subplots(figsize=(6.5, 5))

    markers = {"reconstruction": "o", "single_frame_triangles": "^"}
    colors = {"d455f": "#1f77b4", "l515": "#ff7f0e", "oakd": "#2ca02c"}
    # pipeline_variant is optional -- if present, non-automated paths get a
    # distinct edge color rather than being hidden. This is a real
    # methodological detail worth showing, not something to filter out.
    # Labels match run_pipeline.sh's actual VARIANT naming.
    has_variant = "pipeline_variant" in df.columns
    variant_edge = {"automated": "black", "manual": "red",
                    "automated_sparse": "purple", "manual_sparse": "darkorange"}

    for keys, group in df.groupby(["sensor", "method"] + (["pipeline_variant"] if has_variant else [])):
        sensor, method = keys[0], keys[1]
        variant = keys[2] if has_variant else "automated"
        label = f"{sensor} ({method.replace('_', ' ')})"
        if has_variant and variant != "automated":
            label += f" [{variant}]"
        ax.scatter(
            group["actual_cm"], group["estimated_cm"],
            marker=markers.get(method, "s"),
            c=colors.get(sensor, "gray"),
            edgecolors=variant_edge.get(variant, "black"),
            linewidths=1.5 if (has_variant and variant !=
                               "automated") else 0.5,
            label=label,
            s=60, alpha=0.85
        )

    lims = [
        min(df["actual_cm"].min(), df["estimated_cm"].min()) * 0.9,
        max(df["actual_cm"].max(), df["estimated_cm"].max()) * 1.1
    ]
    x_line = np.linspace(*lims, 100)
    ax.plot(x_line, x_line, "k--", linewidth=1,
            label="$y=x$ (perfect agreement)")
    ax.fill_between(x_line, x_line * (1 - error_band_pct/100), x_line * (1 + error_band_pct/100),
                    color="gray", alpha=0.15, label=f"$\\pm${error_band_pct:.0f}\\% band")

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("Tape-measured DBH (cm)")
    ax.set_ylabel("Estimated DBH (cm)")
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper left",
              bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    ax.set_title("Estimated vs. actual DBH across sensors and methods")
    fig.tight_layout()
    # bbox_inches="tight" makes sure
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    # the external legend doesn't get
    # clipped off the saved file
    plt.close(fig)
    print(f"Saved: {out_path}")


def make_error_bars(df, out_path):
    df = df.copy()
    df["pct_error"] = 100 * (df["estimated_cm"] -
                             df["actual_cm"]) / df["actual_cm"]

    # Include pipeline_variant in the label when present -- if a tree has
    # both an automated result and a manual-crop/sparse-fallback result for
    # the same sensor+method, these are genuinely different results worth
    # showing as separate bars, not collapsing/colliding on the same label.
    if "pipeline_variant" in df.columns:
        df["label"] = (df["tree_id"] + "\n" + df["sensor"] + "\n"
                       + df["pipeline_variant"].where(df["pipeline_variant"] != "automated", ""))
        df["label"] = df["label"].str.rstrip("\n")
    else:
        df["label"] = df["tree_id"] + "\n" + df["sensor"]

    # Safety net: if duplicates still exist within a (label, method) pair
    # for some other reason (e.g. an accidental double-entry), average them
    # rather than crashing -- but warn loudly, since this usually means
    # something in the CSV needs a look, not silent averaging.
    dupe_check = df.groupby(["label", "method"]).size()
    dupes = dupe_check[dupe_check > 1]
    if len(dupes) > 0:
        print(f"WARNING: found {len(dupes)} (label, method) combinations with duplicate "
              f"rows -- averaging them. Check your CSV if this wasn't expected:")
        print(dupes)
        df = df.groupby(["label", "method"], as_index=False).agg(
            {"pct_error": "mean", "tree_id": "first", "sensor": "first"}
        )

    n_labels = df["label"].nunique()
    labels_order = df["label"].drop_duplicates().tolist()

    # Scale height by how many lines the labels actually have (tree+sensor,
    # or tree+sensor+variant) -- a flat per-row height was fine for 1-line
    # labels but squishes multi-line ones. 0.35" was tuned for single-line;
    # multi-line labels need proportionally more room per row.
    max_label_lines = max(lbl.count("\n") + 1 for lbl in labels_order)
    per_row_height = 0.22 * max_label_lines
    fig_height = max(4, per_row_height * n_labels)
    fig, ax = plt.subplots(figsize=(6.5, fig_height))
    methods = df["method"].unique()
    y = np.arange(n_labels)
    height = 0.8 / len(methods)

    for i, method in enumerate(methods):
        sub = df[df["method"] == method].set_index(
            "label").reindex(labels_order)
        ax.barh(y + i * height, sub["pct_error"],
                height, label=method.replace("_", " "))

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y + height * (len(methods) - 1) / 2)
    ax.set_yticklabels(labels_order, fontsize=7)
    ax.invert_yaxis()  # first tree at the top, reading order matches the table
    # Explicit tight y-limits -- matplotlib's default auto-margin is a
    # percentage of the axis range, which becomes visually large empty
    # space once there are many rows. Bound it snugly around the actual
    # bars instead, with just a small fixed padding.
    top_edge = y.max() + height * len(methods) + 0.3
    bottom_edge = y.min() - 0.3
    ax.set_ylim(top_edge, bottom_edge)  # reversed order since axis is inverted
    ax.set_xlabel("Error (%)")
    ax.set_title("Percent error by tree, sensor, and method")
    ax.legend(fontsize=8, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    args = parse_args()
    df = pd.read_csv(args.csv_path)
    required = {"tree_id", "sensor", "method", "actual_cm", "estimated_cm"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"CSV missing required columns: {missing}. "
                           f"Expected columns: {sorted(required)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    make_scatter(df, out_dir / "fig_accuracy_scatter.pdf",
                 args.error_band_pct, args.log_scale)
    make_error_bars(df, out_dir / "fig_error_bars.pdf")


if __name__ == "__main__":
    main()
