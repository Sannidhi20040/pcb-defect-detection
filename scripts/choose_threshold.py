#!/usr/bin/env python3
"""Choose a confidence threshold for inference on the val split only.

Runs the model once on every val board at a very low confidence, then for each candidate
threshold keeps the boxes at or above it and matches them to ground truth (same class,
IoU >= --match-iou, each ground-truth box used once, Ultralytics' matching code). The
threshold with the highest F1 over all val boxes pooled together is chosen.

The script refuses to run on the test split, or on any image whose board is listed as a
test board in prepare_summary.json, so the test boards cannot influence the threshold.

Output: a json with the chosen threshold, precision/recall/F1 overall and per class at that
threshold, the full threshold curve, a mAP cross-check, and the software/hardware used.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import list_images, label_path_for, read_yolo  # noqa: E402
from evaluate import metrics_to_dict, score  # noqa: E402
from prepare_data import board_id  # noqa: E402


def match(pred_xyxy, pred_cls, gt_xyxy, gt_cls, iou_thr):
    """Boolean TP flag per prediction (predictions must be sorted by descending confidence)."""
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import box_iou

    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return np.zeros(len(pred_cls), bool)
    iou = box_iou(torch.from_numpy(gt_xyxy).float(), torch.from_numpy(pred_xyxy).float())
    v = SimpleNamespace(iouv=torch.tensor([iou_thr]))
    return DetectionValidator.match_predictions(v, torch.from_numpy(pred_cls), torch.from_numpy(gt_cls), iou).numpy()[:, 0]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="full-image data.yaml from prepare_data.py")
    ap.add_argument("--split", default="val", choices=["val"], help="only val is allowed")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "threshold_A_val.json")
    a = ap.parse_args()

    from ultralytics import YOLO, __version__ as ul_version

    cfg = yaml.safe_load(a.data.read_text())
    root = Path(cfg["path"])
    names = {int(k): v for k, v in cfg["names"].items()}
    images = list_images(root / cfg[a.split])
    summ = json.loads((root / "prepare_summary.json").read_text())
    test_boards = set((summ.get("boards") or {}).get("test", []))
    leaked = sorted({board_id(p.stem) for p in images} & test_boards)
    if leaked:
        print(f"error: images from test boards {leaked} found in {a.split}; refusing to run", file=sys.stderr)
        return 1
    boards = sorted({board_id(p.stem) for p in images})
    print(f"{len(images)} {a.split} images from boards {boards}; device {a.device}")

    model = YOLO(str(a.weights))
    samples, t0 = [], time.time()
    for p in images:
        r = model.predict(str(p), imgsz=a.imgsz, conf=0.001, iou=a.nms_iou, max_det=a.max_det, device=a.device, verbose=False)[0]
        h, w = r.orig_shape
        gk, gb = read_yolo(label_path_for(p), w, h)
        b = r.boxes
        conf = b.conf.cpu().numpy()
        order = np.argsort(-conf, kind="stable")
        samples.append({"name": p.name, "xyxy": b.xyxy.cpu().numpy()[order], "conf": conf[order],
                        "cls": b.cls.cpu().numpy().astype(int)[order], "gt_xyxy": gb, "gt_cls": gk})
    pred_s = time.time() - t0

    # cross-check: mAP of these predictions with the same scoring as evaluate.py
    check = metrics_to_dict(score(samples, names), names)["overall"]

    thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
    nc = len(names)
    curve, per_class_at = [], {}
    for t in thresholds:
        tp, fp, fn = np.zeros(nc, int), np.zeros(nc, int), np.zeros(nc, int)
        for s in samples:
            keep = s["conf"] >= t
            pb, pk = s["xyxy"][keep], s["cls"][keep]
            hit = match(pb, pk, s["gt_xyxy"], s["gt_cls"], a.match_iou)
            for c in range(nc):
                tp_c = int(hit[pk == c].sum())
                tp[c] += tp_c
                fp[c] += int((pk == c).sum()) - tp_c
                fn[c] += int((s["gt_cls"] == c).sum()) - tp_c
        P, R, F = prf(tp.sum(), fp.sum(), fn.sum())
        macro_f1 = float(np.mean([prf(tp[c], fp[c], fn[c])[2] for c in range(nc)]))
        curve.append({"conf": float(t), "precision": P, "recall": R, "f1": F, "macro_f1": macro_f1,
                      "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum())})
        per_class_at[float(t)] = [
            {"class": names[c], "tp": int(tp[c]), "fp": int(fp[c]), "fn": int(fn[c]),
             **dict(zip(("precision", "recall", "f1"), prf(tp[c], fp[c], fn[c])))}
            for c in range(nc)
        ]

    # highest pooled F1; on a tie, the higher threshold (fewer boxes to review)
    best = max(curve, key=lambda r: (round(r["f1"], 6), r["conf"]))
    best_macro = max(curve, key=lambda r: (round(r["macro_f1"], 6), r["conf"]))
    out = {
        "chosen_conf": best["conf"],
        "rule": f"maximise F1 over all {a.split} boxes pooled, match IoU >= {a.match_iou}, same class",
        "split": a.split,
        "boards": boards,
        "images": len(images),
        "gt_boxes": int(sum(len(s["gt_cls"]) for s in samples)),
        "at_chosen": {k: best[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
        "per_class_at_chosen": per_class_at[best["conf"]],
        "for_reference_macro_f1_argmax": {k: best_macro[k] for k in ("conf", "macro_f1", "f1")},
        "map_cross_check": check,
        "settings": {"weights": str(a.weights.name), "imgsz": a.imgsz, "nms_iou": a.nms_iou, "max_det": a.max_det,
                     "predict_conf": 0.001},
        "env": {"device": a.device, "machine": platform.machine(), "platform": platform.platform(),
                "torch": torch.__version__, "ultralytics": ul_version, "python": platform.python_version(),
                "predict_wall_s": round(pred_s, 1)},
        "curve": curve,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"chosen conf {best['conf']:.2f}: P={best['precision']:.3f} R={best['recall']:.3f} F1={best['f1']:.3f} "
          f"(TP {best['tp']}, FP {best['fp']}, FN {best['fn']})")
    for r in out["per_class_at_chosen"]:
        print(f"    {r['class']:<16} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}  TP {r['tp']} FP {r['fp']} FN {r['fn']}")
    print(f"macro-F1 argmax for reference: conf {best_macro['conf']:.2f}")
    print(f"mAP cross-check on this machine: mAP50={check['mAP50']:.4f} mAP50-95={check['mAP50-95']:.4f}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
