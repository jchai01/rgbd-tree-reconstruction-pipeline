#!/usr/bin/env python3
"""
Build a labeled contact sheet from extracted RGB frames, so you can quickly
scan the whole sequence and identify where tilt/radius transitions happen
(useful for picking --scale-frame-min/--scale-frame-max ranges) without
opening images one by one.

Usage:
    python make_contact_sheet.py dataset/T05_d455f/rgb --every 3 --cols 8
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("rgb_dir", help="Directory of frame_NNNNN.png files")
    p.add_argument("--every", type=int, default=1,
                   help="Include every Nth frame (use >1 if you have hundreds of frames)")
    p.add_argument("--cols", type=int, default=8, help="Grid columns")
    p.add_argument("--thumb-size", type=int, default=160,
                   help="Thumbnail width in pixels")
    p.add_argument("--max-per-sheet", type=int, default=120,
                   help="Split into multiple contact sheet images if more frames than this")
    p.add_argument("--out-prefix", default=None,
                   help="Output filename prefix. Default: saves into "
                        "<dataset_dir>/contact_sheets/<tree_id>_contact_sheet, "
                        "derived automatically from rgb_dir (assumes the standard "
                        "dataset/<tree_id>_<sensor>/rgb/ layout).")
    return p.parse_args()


def main():
    args = parse_args()
    rgb_dir = Path(args.rgb_dir)
    dataset_dir = rgb_dir.parent  # e.g. dataset/T05_d455f/

    if args.out_prefix is None:
        sheets_dir = dataset_dir / "contact_sheets"
        sheets_dir.mkdir(parents=True, exist_ok=True)
        out_prefix = str(sheets_dir / f"{dataset_dir.name}_contact_sheet")
    else:
        out_prefix = args.out_prefix

    files = sorted(rgb_dir.glob("frame_*.png"))
    files = files[::args.every]
    print(f"{len(files)} frames selected (every {args.every}) from {rgb_dir}")

    if not files:
        raise RuntimeError(f"No frame_*.png files found in {rgb_dir}")

    # assume ~16:9, adjust below per actual image
    thumb_h = int(args.thumb_size * 0.5625)
    sample = cv2.imread(str(files[0]))
    aspect = sample.shape[0] / sample.shape[1]
    thumb_h = int(args.thumb_size * aspect)

    for page_start in range(0, len(files), args.max_per_sheet):
        page_files = files[page_start:page_start + args.max_per_sheet]
        rows = (len(page_files) + args.cols - 1) // args.cols
        sheet = np.full((rows * (thumb_h + 20), args.cols *
                        args.thumb_size, 3), 40, dtype=np.uint8)

        for i, f in enumerate(page_files):
            img = cv2.imread(str(f))
            thumb = cv2.resize(img, (args.thumb_size, thumb_h))
            row, col = divmod(i, args.cols)
            y0 = row * (thumb_h + 20)
            x0 = col * args.thumb_size
            sheet[y0:y0 + thumb_h, x0:x0 + args.thumb_size] = thumb

            frame_idx = f.stem.split("_")[-1]
            cv2.putText(sheet, frame_idx, (x0 + 4, y0 + thumb_h + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out_path = f"{out_prefix}_{page_start:04d}.png"
        cv2.imwrite(out_path, sheet)
        print(f"Saved: {out_path} ({len(page_files)} frames, indices "
              f"{page_files[0].stem} to {page_files[-1].stem})")


if __name__ == "__main__":
    main()
