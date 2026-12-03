"""Shared helpers: class names, YOLO label I/O, tiling geometry."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

CLASSES = ["Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper"]
# PKU XML files use lowercase names ("missing_hole"); folders use "Missing_hole".
CANONICAL = {c.lower(): c for c in CLASSES}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")


def canonical(name: str) -> str | None:
    return CANONICAL.get(name.strip().lower().replace(" ", "_"))


def seed_everything(seed: int) -> random.Random:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    return random.Random(seed)


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def label_path_for(img: Path) -> Path:
    """images/<split>/x.jpg -> labels/<split>/x.txt (the Ultralytics convention)."""
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (cls[N], xyxy[N,4]) in pixels. Missing file means no objects."""
    if not path.exists():
        return np.zeros(0, int), np.zeros((0, 4))
    rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array(rows, dtype=float)
    xc, yc, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return a[:, 0].astype(int), np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)


def write_yolo(path: Path, cls: np.ndarray, xyxy: np.ndarray, w: int, h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for c, (x1, y1, x2, y2) in zip(cls, xyxy):
        lines.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def axis_starts(length: int, tile: int, overlap_px: int) -> list[int]:
    """Tile start offsets covering [0, length) with neighbours sharing `overlap_px` pixels.
    The last tile is pushed back to end at the border, so its overlap can be larger."""
    if not 0 <= overlap_px < tile:
        raise ValueError(f"overlap_px must be in [0, {tile}), got {overlap_px}")
    if length <= tile:
        return [0]
    step = tile - overlap_px
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return sorted(set(starts))


def tile_grid(w: int, h: int, tile: int, overlap_px: int) -> list[tuple[int, int, int, int]]:
    """List of (x0, y0, x1, y1) windows. Images smaller than `tile` give one window of the image size."""
    return [
        (x0, y0, min(x0 + tile, w), min(y0 + tile, h))
        for y0 in axis_starts(h, tile, overlap_px)
        for x0 in axis_starts(w, tile, overlap_px)
    ]


def write_data_yaml(root: Path, names: list[str] = CLASSES, splits=SPLITS) -> Path:
    import yaml

    d = {"path": str(root.resolve()), "names": {i: n for i, n in enumerate(names)}}
    for s in splits:
        if (root / "images" / s).is_dir():
            d[s] = f"images/{s}"
    p = root / "data.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return p
