#!/usr/bin/env python3
"""Convert the PKU PCB defect dataset (VOC XML) to YOLO format with a board-held-out split.

Expected input (Kaggle "akhatova/pcb-defects"):
  PCB_DATASET/Annotations/<Class>/*.xml
  PCB_DATASET/images/<Class>/*.jpg
The `rotation/` and `PCB_USED/` folders are ignored on purpose: rotation/ holds rotated
copies of the same boards, which would leak test images into training.

Output:
  <out>/images/{train,val,test}/*.jpg   (copied or symlinked)
  <out>/labels/{train,val,test}/*.txt   (class xc yc w h, normalised to the real image size)
  <out>/data.yaml, <out>/split.csv, <out>/prepare_summary.json

PKU defects were added artificially to a small set of source boards, and the image name starts
with the board ID (`01_missing_hole_01` is board 01). A random image-level split would put the
same board in train and test, so the default split holds out whole boards:

  train  01 05 06 07 08 09 12
  val    04
  test   10 11

Every board in the data must be assigned to exactly one split, otherwise the script stops.
`--split-mode stratified` keeps the old image-level split (stratified on the defect class,
fixed seed) for comparison only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, IMG_EXTS, SPLITS, canonical, seed_everything, write_data_yaml, write_yolo  # noqa: E402

SKIP_DIRS = {"rotation", "PCB_USED"}


def find_pairs(src: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    warnings = []
    images = {}
    for p in src.rglob("*"):
        if p.suffix.lower() in IMG_EXTS and not SKIP_DIRS & set(p.parts):
            if p.stem in images:
                warnings.append(f"duplicate image stem {p.stem}: {images[p.stem]} and {p}")
            images[p.stem] = p
    pairs = []
    for xp in sorted(src.rglob("*.xml")):
        if SKIP_DIRS & set(xp.parts):
            continue
        img = images.get(xp.stem)
        if img is None:
            fname = ET.parse(xp).getroot().findtext("filename", "")
            img = images.get(Path(fname).stem)
        if img is None:
            warnings.append(f"{xp}: no matching image, skipped")
            continue
        pairs.append((xp, img))
    return pairs, warnings


def parse(xp: Path, w: int, h: int, warnings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    cls, boxes = [], []
    for obj in ET.parse(xp).getroot().iter("object"):
        name = canonical(obj.findtext("name", ""))
        bb = obj.find("bndbox")
        if name is None or bb is None:
            warnings.append(f"{xp}: unknown class or missing box ({obj.findtext('name')}), dropped")
            continue
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 < x1:
            x1, x2 = x2, x1
            warnings.append(f"{xp}: swapped x coordinates, fixed")
        if y2 < y1:
            y1, y2 = y2, y1
            warnings.append(f"{xp}: swapped y coordinates, fixed")
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            warnings.append(f"{xp}: box clipped to image {w}x{h}")
        if cx2 - cx1 < 1 or cy2 - cy1 < 1:
            warnings.append(f"{xp}: degenerate box after clipping, dropped")
            continue
        cls.append(CLASSES.index(name))
        boxes.append((cx1, cy1, cx2, cy2))
    return np.array(cls, int), np.array(boxes, float).reshape(-1, 4)


def stratified_split(items: dict[str, int], ratios: tuple[float, float, float], rng) -> dict[str, str]:
    """items: stem -> stratum class id. Returns stem -> split. Deterministic for a given seed."""
    by_cls = defaultdict(list)
    for stem, c in sorted(items.items()):
        by_cls[c].append(stem)
    out = {}
    for c in sorted(by_cls):
        stems = by_cls[c]
        rng.shuffle(stems)
        n = len(stems)
        n_test = int(round(n * ratios[2]))
        n_val = int(round(n * ratios[1]))
        for i, s in enumerate(stems):
            out[s] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


TRAIN_BOARDS = ["01", "05", "06", "07", "08", "09", "12"]
VAL_BOARDS = ["04"]
TEST_BOARDS = ["10", "11"]


def board_id(stem: str) -> str:
    """'01_missing_hole_01' -> '01'."""
    b = stem.split("_", 1)[0]
    if not b.isdigit():
        raise ValueError(f"cannot read a board ID from image name {stem!r}")
    return b


def board_split(stems: list[str], boards: dict[str, list[str]]) -> dict[str, str]:
    """stem -> split from fixed board lists. Fails on overlapping lists or unassigned boards."""
    owner = {}
    for split, ids in boards.items():
        for b in ids:
            if b in owner:
                raise ValueError(f"board {b} is listed in both {owner[b]} and {split}")
            owner[b] = split
    found = {board_id(s) for s in stems}
    missing = sorted(found - owner.keys())
    if missing:
        raise ValueError(f"boards {missing} are in the data but not assigned to any split")
    return {s: owner[board_id(s)] for s in stems}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="PCB_DATASET folder")
    ap.add_argument("--out", type=Path, required=True, help="output root for the YOLO dataset")
    ap.add_argument("--split-mode", choices=["board", "stratified"], default="board")
    ap.add_argument("--train-boards", nargs="+", default=TRAIN_BOARDS)
    ap.add_argument("--val-boards", nargs="+", default=VAL_BOARDS)
    ap.add_argument("--test-boards", nargs="+", default=TEST_BOARDS)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"),
                    help="only for --split-mode stratified")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--link", choices=["copy", "symlink"], default="copy", help="how to place images in --out")
    ap.add_argument("--max-per-class", type=int, default=0, help="limit images per class (smoke tests only)")
    args = ap.parse_args()
    if abs(sum(args.ratios) - 1) > 1e-6:
        ap.error("--ratios must sum to 1")

    rng = seed_everything(args.seed)
    pairs, warnings = find_pairs(args.src)
    if not pairs:
        print(f"No XML/image pairs found under {args.src}", file=sys.stderr)
        return 1

    records = {}
    for xp, img in pairs:
        with Image.open(img) as im:
            w, h = im.size
        cls, boxes = parse(xp, w, h, warnings)
        if len(cls) == 0:
            warnings.append(f"{xp}: no valid boxes, image skipped")
            continue
        records[img.stem] = dict(img=img, w=w, h=h, cls=cls, boxes=boxes, stratum=Counter(cls.tolist()).most_common(1)[0][0])

    if args.max_per_class:
        keep, seen = {}, Counter()
        for stem in sorted(records):
            s = records[stem]["stratum"]
            if seen[s] < args.max_per_class:
                keep[stem] = records[stem]
                seen[s] += 1
        records = keep

    boards = {"train": args.train_boards, "val": args.val_boards, "test": args.test_boards}
    if args.split_mode == "board":
        try:
            split = board_split(sorted(records), boards)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        for s_, ids in boards.items():
            for b in ids:
                if not any(board_id(k) == b for k, v in split.items() if v == s_):
                    warnings.append(f"board {b} ({s_}) has no images")
    else:
        split = stratified_split({k: v["stratum"] for k, v in records.items()}, tuple(args.ratios), rng)

    if args.out.exists():
        for sub in ("images", "labels"):
            shutil.rmtree(args.out / sub, ignore_errors=True)
    for s in SPLITS:
        (args.out / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / s).mkdir(parents=True, exist_ok=True)

    summary = {s: {"images": 0, "boxes": Counter(), "boards": Counter()} for s in SPLITS}
    rows = []
    for stem in sorted(records):
        r, s = records[stem], split[stem]
        dst = args.out / "images" / s / f"{stem}{r['img'].suffix.lower()}"
        if args.link == "symlink":
            os.symlink(r["img"].resolve(), dst)
        else:
            shutil.copy2(r["img"], dst)
        write_yolo(args.out / "labels" / s / f"{stem}.txt", r["cls"], r["boxes"], r["w"], r["h"])
        summary[s]["images"] += 1
        summary[s]["boxes"].update(CLASSES[c] for c in r["cls"])
        summary[s]["boards"][board_id(stem) if args.split_mode == "board" else "n/a"] += 1
        rows.append([stem, board_id(stem) if args.split_mode == "board" else "", s, CLASSES[r["stratum"]],
                     r["w"], r["h"], len(r["cls"]), str(r["img"])])

    with open(args.out / "split.csv", "w", newline="") as f:
        csv.writer(f).writerows([["stem", "board", "split", "class", "width", "height", "n_boxes", "source"]] + rows)
    yaml_path = write_data_yaml(args.out)
    for s in SPLITS:
        absent = [c for c in CLASSES if summary[s]["boxes"][c] == 0]
        if summary[s]["images"] and absent:
            warnings.append(f"{s} split has no boxes of {absent}")
    summ = {
        "split_mode": args.split_mode,
        "boards": boards if args.split_mode == "board" else None,
        "seed": args.seed,
        "ratios": list(args.ratios) if args.split_mode == "stratified" else None,
        "source": str(args.src),
        "splits": {s: {"images": v["images"], "images_per_board": dict(sorted(v["boards"].items())),
                       "boxes": dict(v["boxes"])} for s, v in summary.items()},
        "warnings": warnings,
    }
    (args.out / "prepare_summary.json").write_text(json.dumps(summ, indent=2))

    print(f"Wrote {yaml_path} (split mode: {args.split_mode})")
    for s in SPLITS:
        print(f"  {s:<5} {summary[s]['images']:>4} images  " + "  ".join(f"{c}={summary[s]['boxes'][c]}" for c in CLASSES))
        if args.split_mode == "board":
            print("        boards: " + "  ".join(f"{b}={n}" for b, n in sorted(summary[s]["boards"].items())))
    print(f"  {len(warnings)} warnings (see prepare_summary.json)")
    for w_ in warnings[:10]:
        print(f"    {w_}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
