#!/usr/bin/env python3
"""Sanity-check object detection labels before training.

Works on either layout:

  VOC   the raw PKU / Kaggle "akhatova/pcb-defects" folder
        PCB_DATASET/Annotations/<Class>/*.xml and PCB_DATASET/images/<Class>/*.jpg
        (groups = class folders, since the raw data has no splits)

  YOLO  a converted dataset
        <root>/images/{train,val,test}/*.jpg and <root>/labels/{train,val,test}/*.txt
        class names come from <root>/data.yaml or --names

For every group it prints the class distribution, box sizes in original pixels,
how big those boxes become after a letterbox resize to --imgsz, and every label
that is out of range, swapped, empty or inconsistent with the image on disk.
It also draws the ground-truth boxes on --per-split random images per group,
plus a zoomed crop of each box, so tiny defects are actually visible.

Usage:
  python scripts/check_labels.py /path/to/PCB_DATASET --out label_check
  python scripts/check_labels.py /path/to/pcb_yolo_dataset --out label_check
"""

from __future__ import annotations

import argparse
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_NAMES = ["Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper"]
PALETTE = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255)]


@dataclass
class Box:
    cls: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Sample:
    group: str
    label_path: Path
    image_path: Path | None
    width: int | None  # as stated by the label file (VOC) or read from the image (YOLO)
    height: int | None
    boxes: list[Box] = field(default_factory=list)


# ---------------------------------------------------------------- loading


def index_images(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS}


def image_size(path: Path) -> tuple[int, int] | None:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return img.shape[1], img.shape[0]


def load_voc(root: Path, problems: list[str]) -> list[Sample]:
    # rotation/ and PCB_USED/ are extra copies / templates, not part of the labelled set
    skip = {"rotation", "PCB_USED"}
    xmls = sorted(p for p in root.rglob("*.xml") if not skip & set(p.parts))
    images = {k: v for k, v in index_images(root).items() if not skip & set(v.parts)}
    samples = []
    for xp in xmls:
        try:
            tree = ET.parse(xp).getroot()
        except ET.ParseError as e:
            problems.append(f"{xp}: XML parse error: {e}")
            continue
        size = tree.find("size")
        w = int(float(size.findtext("width", "0"))) if size is not None else None
        h = int(float(size.findtext("height", "0"))) if size is not None else None
        fname = tree.findtext("filename", "")
        img = images.get(Path(fname).stem) or images.get(xp.stem)
        group = xp.parent.name
        s = Sample(group, xp, img, w, h)
        for obj in tree.iter("object"):
            bb = obj.find("bndbox")
            if bb is None:
                problems.append(f"{xp}: object without bndbox")
                continue
            vals = [float(bb.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax")]
            raw = obj.findtext("name", "?").strip()
            # PKU XML uses lowercase names ("missing_hole"); map them onto the canonical spelling
            name = next((n for n in DEFAULT_NAMES if n.lower() == raw.lower()), raw)
            s.boxes.append(Box(name, *vals))
        samples.append(s)
    return samples


def load_yolo(root: Path, names: list[str], problems: list[str]) -> list[Sample]:
    samples = []
    img_root, lbl_root = root / "images", root / "labels"
    splits = sorted(p.name for p in img_root.iterdir() if p.is_dir()) if img_root.is_dir() else []
    for split in splits:
        images = index_images(img_root / split)
        labels = {p.stem: p for p in (lbl_root / split).glob("*.txt")}
        for stem in sorted(set(images) - set(labels)):
            problems.append(f"{split}/{stem}: image has no label file (treated as background)")
        for stem in sorted(set(labels) - set(images)):
            problems.append(f"{split}/{stem}: label file has no image")
        for stem in sorted(set(images) & set(labels)):
            sz = image_size(images[stem])
            if sz is None:
                problems.append(f"{images[stem]}: unreadable image")
                continue
            w, h = sz
            s = Sample(split, labels[stem], images[stem], w, h)
            for ln, line in enumerate(labels[stem].read_text().splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    problems.append(f"{labels[stem]}:{ln}: expected 5 fields, got {len(parts)}")
                    continue
                cid = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:])
                if not all(0.0 <= v <= 1.0 for v in (xc, yc, bw, bh)):
                    problems.append(
                        f"{labels[stem]}:{ln}: normalised value outside [0,1] "
                        f"({xc:.4f} {yc:.4f} {bw:.4f} {bh:.4f}); not normalised, or xyxy written as xywh?"
                    )
                if not 0 <= cid < len(names):
                    problems.append(f"{labels[stem]}:{ln}: class id {cid} not in names (nc={len(names)})")
                cname = names[cid] if 0 <= cid < len(names) else f"id{cid}"
                s.boxes.append(Box(cname, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
            samples.append(s)
    return samples


# ---------------------------------------------------------------- checks


def check_sample(s: Sample, known: set[str], fmt: str, problems: list[str]) -> None:
    tag = str(s.label_path)
    if s.image_path is None:
        problems.append(f"{tag}: no matching image found")
    elif fmt == "voc":
        real = image_size(s.image_path)
        if real is None:
            problems.append(f"{s.image_path}: unreadable image")
        elif s.width and (real[0], real[1]) != (s.width, s.height):
            problems.append(f"{tag}: XML size {s.width}x{s.height} != image {real[0]}x{real[1]}")
            s.width, s.height = real
        elif not s.width:
            s.width, s.height = real
    if not s.boxes:
        problems.append(f"{tag}: no boxes")
    for b in s.boxes:
        if b.cls not in known:
            problems.append(f"{tag}: unknown class '{b.cls}'")
        if any(np.isnan(v) for v in (b.x1, b.y1, b.x2, b.y2)):
            problems.append(f"{tag}: missing coordinate")
            continue
        if b.x2 <= b.x1 or b.y2 <= b.y1:
            problems.append(f"{tag}: swapped or zero-size box {b.cls} ({b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f})")
        if s.width and (b.x1 < -1 or b.y1 < -1 or b.x2 > s.width + 1 or b.y2 > s.height + 1):
            problems.append(
                f"{tag}: box outside {s.width}x{s.height} image {b.cls} ({b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f})"
            )
        if s.width and (b.x2 - b.x1) * (b.y2 - b.y1) > 0.25 * s.width * s.height:
            problems.append(f"{tag}: box covers >25% of the image ({b.cls}); suspicious for small PCB defects")
    group = next((n for n in known if n.lower() == s.group.lower()), s.group)
    if fmt == "voc" and group in known:
        wrong = {b.cls for b in s.boxes} - {group}
        if wrong:
            problems.append(f"{tag}: in folder '{s.group}' but contains classes {sorted(wrong)}")


# ---------------------------------------------------------------- reporting


def pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q)) if len(a) else float("nan")


def print_stats(group: str, samples: list[Sample], names: list[str], imgsz: int) -> None:
    inst, imgs = Counter(), Counter()
    ws, hs, short_at_imgsz, res = [], [], [], Counter()
    for s in samples:
        for c in {b.cls for b in s.boxes}:
            imgs[c] += 1
        if s.width:
            res[f"{s.width}x{s.height}"] += 1
        scale = imgsz / max(s.width, s.height) if s.width else float("nan")
        for b in s.boxes:
            inst[b.cls] += 1
            w, h = b.x2 - b.x1, b.y2 - b.y1
            if not (w > 0 and h > 0):  # swapped/empty boxes are reported as problems, not sized
                continue
            ws.append(w)
            hs.append(h)
            short_at_imgsz.append(min(w, h) * scale)
    ws, hs, sh = np.array(ws), np.array(hs), np.array(short_at_imgsz)
    n_box = int(sum(inst.values()))
    print(f"\n=== {group}: {len(samples)} images, {n_box} boxes ===")
    print("  class distribution (instances / images containing it):")
    for i, c in enumerate(names + sorted(set(inst) - set(names))):
        cid = str(i) if i < len(names) else "?"
        print(f"    {cid:>2} {c:<16} {inst[c]:>5} / {imgs[c]:>4}")
    if not n_box:
        return
    print(f"  image resolutions: " + ", ".join(f"{k} ({v})" for k, v in res.most_common(5)))
    print("  box size in original pixels:     min   p10   median   p90    max")
    for lab, a in (("width ", ws), ("height", hs)):
        print(f"    {lab}                       {a.min():5.0f} {pct(a,10):5.0f} {np.median(a):7.0f} {pct(a,90):5.0f} {a.max():6.0f}")
    print(f"  shorter box side after letterbox to imgsz={imgsz}:")
    print(f"    min {sh.min():.1f}px  median {np.median(sh):.1f}px  p90 {pct(sh,90):.1f}px; "
          f"{(sh < 8).mean():.0%} of boxes < 8px, {(sh < 16).mean():.0%} < 16px")


def draw(samples: list[Sample], out: Path, names: list[str], n: int, rng: random.Random) -> None:
    by_group = defaultdict(list)
    for s in samples:
        if s.image_path is not None and s.boxes:
            by_group[s.group].append(s)
    for group, ss in by_group.items():
        d = out / group
        d.mkdir(parents=True, exist_ok=True)
        for s in rng.sample(ss, min(n, len(ss))):
            img = cv2.imread(str(s.image_path))
            if img is None:
                continue
            H, W = img.shape[:2]
            thick = max(2, round(max(H, W) / 400))
            crops = []
            for b in s.boxes:
                col = PALETTE[names.index(b.cls) % len(PALETTE)] if b.cls in names else (255, 255, 255)
                x1, y1, x2, y2 = (int(round(v)) for v in (b.x1, b.y1, b.x2, b.y2))
                # zoomed crop with 3x context, taken before drawing on the full image
                cx, cy, r = (x1 + x2) // 2, (y1 + y2) // 2, max(40, int(1.5 * max(x2 - x1, y2 - y1)))
                cx1, cy1, cx2, cy2 = max(0, cx - r), max(0, cy - r), min(W, cx + r), min(H, cy + r)
                if cx2 > cx1 and cy2 > cy1:
                    crop = img[cy1:cy2, cx1:cx2].copy()
                    cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), col, 2)
                    crop = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_NEAREST)
                    cv2.putText(crop, b.cls, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                    crops.append(crop)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
                cv2.putText(img, b.cls, (x1, max(0, y1 - 3 * thick)), cv2.FONT_HERSHEY_SIMPLEX,
                            thick / 3, col, max(1, thick // 2), cv2.LINE_AA)
            scale = 1600 / max(H, W)
            small = cv2.resize(img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
            if crops:
                per_row = max(1, small.shape[1] // 200)
                rows = []
                for i in range(0, len(crops), per_row):
                    row = crops[i:i + per_row]
                    row += [np.zeros_like(crops[0])] * (per_row - len(row))
                    rows.append(np.hstack(row))
                strip = np.vstack(rows)
                pad = np.zeros((strip.shape[0], small.shape[1] - strip.shape[1], 3), np.uint8)
                small = np.vstack([small, np.hstack([strip, pad])])
            cv2.imwrite(str(d / f"{s.image_path.stem}_gt.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  drew {min(n, len(ss))} images -> {d}")


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="dataset folder (raw VOC or converted YOLO)")
    ap.add_argument("--format", choices=["auto", "voc", "yolo"], default="auto")
    ap.add_argument("--names", nargs="*", help="class names in ID order (YOLO); default: data.yaml or PKU order")
    ap.add_argument("--imgsz", type=int, default=640, help="training size used to report shrunken box sizes")
    ap.add_argument("--per-split", type=int, default=10, help="images to draw per split / group")
    ap.add_argument("--out", type=Path, default=Path("label_check"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-problems", type=int, default=50, help="problems to print (all are written to file)")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    fmt = args.format
    if fmt == "auto":
        fmt = "yolo" if (root / "labels").is_dir() else "voc"

    names = args.names
    if not names and (root / "data.yaml").exists():
        import yaml

        y = yaml.safe_load((root / "data.yaml").read_text())
        names = list(y["names"].values()) if isinstance(y["names"], dict) else list(y["names"])
    names = names or DEFAULT_NAMES

    problems: list[str] = []
    samples = load_voc(root, problems) if fmt == "voc" else load_yolo(root, names, problems)
    if not samples:
        print(f"No labelled samples found under {root} (format={fmt}).", file=sys.stderr)
        return 1
    for s in samples:
        check_sample(s, set(names), fmt, problems)

    print(f"Dataset: {root}  format={fmt}  classes={names}")
    groups = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)
    for g in sorted(groups):
        print_stats(g, groups[g], names, args.imgsz)
    if len(groups) > 1:
        print_stats("ALL", samples, names, args.imgsz)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "problems.txt").write_text("\n".join(problems) + ("\n" if problems else ""))
    print(f"\n=== problems: {len(problems)} (full list in {args.out / 'problems.txt'}) ===")
    kinds = Counter(p.split(": ", 1)[1].split(" (")[0].split(" '")[0] for p in problems if ": " in p)
    for k, v in kinds.most_common():
        print(f"  {v:>5}  {k}")
    for p in problems[: args.max_problems]:
        print(f"  {p}")

    print("\nDrawing ground truth:")
    draw(samples, args.out, names, args.per_split, random.Random(args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
