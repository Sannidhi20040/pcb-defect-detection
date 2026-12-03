#!/usr/bin/env python3
"""Cut a prepared full-image YOLO dataset into overlapping square tiles.

PKU boards are about 3000x1600 px and most defects are a few tens of pixels wide.
Resizing a whole board to 640 shrinks each defect by ~5x; tiling keeps native resolution.

For each split in --splits:
  - every image is cut into --tile x --tile windows sharing --overlap-px pixels with each neighbour
    (the last row/column is shifted back so it ends exactly at the image border)
  - a box is kept in a tile if at least --min-visibility of its area falls inside it,
    and is clipped to the tile
  - tiles without boxes are kept at --empty-ratio x (number of non-empty tiles), sampled
    with --seed, so the model still sees clean copper and background

Output: <out>/images/<split>/, <out>/labels/<split>/, <out>/data.yaml and <out>/tiles.csv
(tile name -> source image and offset). The test split is never tiled here: evaluate.py
tiles test images on the fly and scores predictions at full-image level.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import list_images, read_yolo, seed_everything, tile_grid, write_data_yaml, write_yolo  # noqa: E402


def boxes_in_window(cls, xyxy, win, min_vis):
    x0, y0, x1, y1 = win
    if len(cls) == 0:
        return cls, xyxy
    c = xyxy.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(x0, x1)
    c[:, [1, 3]] = c[:, [1, 3]].clip(y0, y1)
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    vis = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    keep = (vis >= min_vis * area) & (c[:, 2] - c[:, 0] >= 2) & (c[:, 3] - c[:, 1] >= 2)
    c = c[keep] - np.array([x0, y0, x0, y0])
    return cls[keep], c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="prepared full-image dataset root (from prepare_data.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap-px", type=int, default=192,
                    help="pixels shared by neighbouring tiles; 192 keeps any box up to 192 px wide whole in some tile")
    ap.add_argument("--min-visibility", type=float, default=0.5)
    ap.add_argument("--empty-ratio", type=float, default=0.25, help="empty tiles kept per non-empty tile")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality for tiles")
    args = ap.parse_args()

    rng = seed_everything(args.seed)
    for sub in ("images", "labels"):
        shutil.rmtree(args.out / sub, ignore_errors=True)

    rows, stats = [], {}
    for split in args.splits:
        img_dir = args.src / "images" / split
        if not img_dir.is_dir():
            print(f"skip {split}: {img_dir} not found")
            continue
        plan_full, plan_empty = [], []  # (img, win, cls, boxes)
        for img in list_images(img_dir):
            im = cv2.imread(str(img))
            h, w = im.shape[:2]
            cls, xyxy = read_yolo(args.src / "labels" / split / f"{img.stem}.txt", w, h)
            for win in tile_grid(w, h, args.tile, args.overlap_px):
                tc, tb = boxes_in_window(cls, xyxy, win, args.min_visibility)
                (plan_full if len(tc) else plan_empty).append((img, win, tc, tb))
        k = min(len(plan_empty), int(round(args.empty_ratio * len(plan_full))))
        chosen = plan_full + rng.sample(plan_empty, k)
        chosen.sort(key=lambda t: (t[0].name, t[1][1], t[1][0]))

        cache_path, cache_img = None, None
        for img, (x0, y0, x1, y1), tc, tb in chosen:
            if img != cache_path:
                cache_path, cache_img = img, cv2.imread(str(img))
            name = f"{img.stem}__x{x0}_y{y0}"
            crop = cache_img[y0:y1, x0:x1]
            out_img = args.out / "images" / split / f"{name}.jpg"
            out_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img), crop, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            write_yolo(args.out / "labels" / split / f"{name}.txt", tc, tb, x1 - x0, y1 - y0)
            rows.append([name, split, img.name, x0, y0, x1 - x0, y1 - y0, len(tc)])
        stats[split] = {"tiles_with_boxes": len(plan_full), "empty_tiles_total": len(plan_empty), "empty_tiles_kept": k}
        print(f"{split}: {len(plan_full)} tiles with boxes, kept {k}/{len(plan_empty)} empty tiles")

    with open(args.out / "tiles.csv", "w", newline="") as f:
        csv.writer(f).writerows([["tile", "split", "source_image", "x0", "y0", "width", "height", "n_boxes"]] + rows)
    write_data_yaml(args.out, splits=args.splits)
    meta = {k: getattr(args, k) for k in ("tile", "overlap_px", "min_visibility", "empty_ratio", "seed")}
    (args.out / "tile_summary.json").write_text(json.dumps({"params": meta, "splits": stats}, indent=2))
    print(f"Wrote {args.out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
