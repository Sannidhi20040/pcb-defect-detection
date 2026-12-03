#!/usr/bin/env python3
"""Detect PCB defects with model A (YOLOv8s trained on full boards at imgsz 1280).

Usage:
  python inference.py path/to/board.jpg              # one image
  python inference.py path/to/folder --out preds/    # every image in a folder

The weights are not in git. Download them from the GitHub release (see README) to
models/pcb_defect_yolov8s_A.pt, or pass --weights.

The default confidence threshold is the one chosen on the val board (04) by
scripts/choose_threshold.py and stored in results/threshold_A_val.json. It was never
tuned on the test boards. Lower it to find more defects at the cost of more false alarms.

Output per image: an annotated copy (<out>/<name>) and the boxes in <out>/predictions.json
(class, confidence, x1 y1 x2 y2 in original pixels). The script reports detections only;
it does not grade boards.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "pcb_defect_yolov8s_A.pt"
THRESHOLD_FILE = ROOT / "results" / "threshold_A_val.json"
PINNED_ULTRALYTICS = "8.4.200"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def default_conf() -> float | None:
    if THRESHOLD_FILE.exists():
        return float(json.loads(THRESHOLD_FILE.read_text())["chosen_conf"])
    return None


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="image file or folder of images")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=default_conf(),
                    help=f"confidence threshold (default: chosen on val, from {THRESHOLD_FILE.relative_to(ROOT)})")
    ap.add_argument("--imgsz", type=int, default=1280, help="must match training (1280 for model A)")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU, as in evaluation")
    ap.add_argument("--device", default=None, help="'0', 'mps' or 'cpu' (default: best available)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "inference")
    a = ap.parse_args()

    if a.conf is None:
        ap.error(f"{THRESHOLD_FILE} not found; pass --conf")
    if not a.weights.exists():
        print(f"error: weights not found at {a.weights}. Download them from the GitHub release (see README).", file=sys.stderr)
        return 1
    if a.source.is_dir():
        images = sorted(p for p in a.source.iterdir() if p.suffix.lower() in IMG_EXTS)
    elif a.source.exists():
        images = [a.source]
    else:
        print(f"error: {a.source} does not exist", file=sys.stderr)
        return 1
    if not images:
        print(f"error: no images in {a.source}", file=sys.stderr)
        return 1

    import cv2
    from ultralytics import YOLO, __version__ as ul_version

    if ul_version != PINNED_ULTRALYTICS:
        print(f"warning: ultralytics {ul_version} installed; results were produced with {PINNED_ULTRALYTICS} "
              f"(pip install -r requirements.txt)", file=sys.stderr)

    device = a.device or pick_device()
    model = YOLO(str(a.weights))
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"weights": a.weights.name, "imgsz": a.imgsz, "conf": a.conf, "iou": a.iou, "device": device, "images": []}
    for p in images:
        r = model.predict(str(p), imgsz=a.imgsz, conf=a.conf, iou=a.iou, device=device, verbose=False)[0]
        boxes = [
            {"class": r.names[int(c)], "confidence": round(float(s), 4), "xyxy": [round(float(v), 1) for v in b]}
            for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
        ]
        cv2.imwrite(str(a.out / p.name), r.plot(line_width=3))
        report["images"].append({"image": str(p), "width": r.orig_shape[1], "height": r.orig_shape[0],
                                 "inference_ms": round(r.speed["inference"], 1), "detections": boxes})
        counts = {}
        for b in boxes:
            counts[b["class"]] = counts.get(b["class"], 0) + 1
        print(f"{p.name}: {len(boxes)} detections " + (str(counts) if counts else ""))
    (a.out / "predictions.json").write_text(json.dumps(report, indent=2))
    print(f"conf {a.conf} | imgsz {a.imgsz} | device {device} | wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
