#!/usr/bin/env python3
"""Draw model A's test-board predictions next to the ground truth.

Input: results/eval/predictions_A_test.json (written by evaluate.py on Kaggle) and the
confidence threshold chosen on val (results/threshold_A_val.json). Only images from the test
boards are accepted. Predictions at or above the threshold are matched to ground truth
(same class, IoU >= 0.5, each ground-truth box used once).

Per-image counts go to results/samples_A_test.json. Each output image has three parts:
  left   ground truth: matched boxes in green, missed boxes (false negatives) in orange
  right  predictions: correct boxes (true positives) in green, false positives in red
  bottom native-resolution crops around errors first, then around correct detections

Selection (fixed rules, no hand picking):
  typical  per class, the image whose F1 is closest to that class's median image F1
  failure  the image with the most false positives, the image with the most missed boxes,
           and the image with the lowest mean IoU among its correct detections (worst boxes)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from choose_threshold import match  # noqa: E402
from common import CLASSES  # noqa: E402
from prepare_data import board_id  # noqa: E402

GREEN, RED, ORANGE, WHITE, BLACK = (60, 180, 60), (40, 40, 230), (0, 140, 255), (255, 255, 255), (0, 0, 0)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def analyse(rec, conf):
    gb = np.array([g["xyxy"] for g in rec["gt"]], float).reshape(-1, 4)
    gk = np.array([CLASSES.index(g["cls"]) for g in rec["gt"]], int)
    preds = sorted((p for p in rec["pred"] if p["conf"] >= conf), key=lambda p: -p["conf"])
    pb = np.array([p["xyxy"] for p in preds], float).reshape(-1, 4)
    pk = np.array([CLASSES.index(p["cls"]) for p in preds], int)
    pc = np.array([p["conf"] for p in preds], float)
    tp = match(pb, pk, gb, gk, 0.5)
    # which GT boxes were found: best same-class IoU >= 0.5 among true positives
    iou = iou_matrix(pb, gb)
    found = np.zeros(len(gk), bool)
    tp_ious = []
    for i in np.where(tp)[0]:
        cand = np.where((gk == pk[i]) & ~found & (iou[i] >= 0.5))[0]
        if len(cand):
            j = cand[np.argmax(iou[i, cand])]
            found[j] = True
            tp_ious.append(float(iou[i, j]))
    n_tp, n_fp, n_fn = int(tp.sum()), int((~tp).sum()), int((~found).sum())
    p = n_tp / (n_tp + n_fp) if n_tp + n_fp else 1.0
    r = n_tp / (n_tp + n_fn) if n_tp + n_fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(gb=gb, gk=gk, pb=pb, pk=pk, pc=pc, tp=tp, found=found, n_tp=n_tp, n_fp=n_fp, n_fn=n_fn, f1=f1,
                mean_tp_iou=float(np.mean(tp_ious)) if tp_ious else None)


def box(img, b, color, text=None, t=6):
    x1, y1, x2, y2 = (int(round(v)) for v in b)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
    if text:
        cv2.putText(img, text, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4, cv2.LINE_AA)


def header(width, text, h=70):
    bar = np.full((h, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.1, BLACK, 2, cv2.LINE_AA)
    return bar


def render(img, a, title, panel_w=1300, crop=360, n_crops=4):
    gt_img, pr_img = img.copy(), img.copy()
    for b, k, f in zip(a["gb"], a["gk"], a["found"]):
        box(gt_img, b, GREEN if f else ORANGE, None if f else f"missed {CLASSES[k]}")
    for b, k, c, ok in zip(a["pb"], a["pk"], a["pc"], a["tp"]):
        box(pr_img, b, GREEN if ok else RED, f"{CLASSES[k]} {c:.2f}")
    s = panel_w / img.shape[1]
    small = lambda z: cv2.resize(z, (panel_w, int(round(z.shape[0] * s))), interpolation=cv2.INTER_AREA)  # noqa: E731
    left = np.vstack([header(panel_w, "Ground truth (orange = missed)"), small(gt_img)])
    right = np.vstack([header(panel_w, "Model A predictions (red = false positive)"), small(pr_img)])
    gap = np.full((left.shape[0], 20, 3), 255, np.uint8)
    top = np.hstack([left, gap, right])

    # crops: errors first (FP, then FN), then correct detections; drawn on a copy with both GT and predictions
    both = img.copy()
    for b, f in zip(a["gb"], a["found"]):
        box(both, b, GREEN if f else ORANGE, t=2)
    for b, ok in zip(a["pb"], a["tp"]):
        box(both, b, GREEN if ok else RED, t=2)
    centres = [("FP", b) for b, ok in zip(a["pb"], a["tp"]) if not ok]
    centres += [("missed", b) for b, f in zip(a["gb"], a["found"]) if not f]
    centres += [("TP", b) for b, ok in zip(a["pb"], a["tp"]) if ok]
    h, w = img.shape[:2]
    tiles = []
    for tag, b in centres[:n_crops]:
        cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
        x0, y0 = min(max(0, cx - crop // 2), max(0, w - crop)), min(max(0, cy - crop // 2), max(0, h - crop))
        c = both[y0 : y0 + crop, x0 : x0 + crop].copy()
        cv2.putText(c, tag, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, BLACK, 5, cv2.LINE_AA)
        cv2.putText(c, tag, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2, cv2.LINE_AA)
        tiles.append(cv2.resize(c, (crop * 3 // 2, crop * 3 // 2), interpolation=cv2.INTER_NEAREST))
    rows = [header(top.shape[1], title, 80), top]
    if tiles:
        strip = np.full((tiles[0].shape[0], top.shape[1], 3), 255, np.uint8)
        x = 0
        for t in tiles:
            if x + t.shape[1] > strip.shape[1]:
                break
            strip[:, x : x + t.shape[1]] = t
            x += t.shape[1] + 20
        rows += [header(top.shape[1], "Native-resolution crops, enlarged 1.5x (green = correct, red = false positive, orange = missed)"), strip]
    return np.vstack(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", type=Path, default=ROOT / "results/eval/predictions_A_test.json")
    ap.add_argument("--threshold", type=Path, default=ROOT / "results/threshold_A_val.json")
    ap.add_argument("--split-summary", type=Path, default=ROOT / "results/data_prepare_summary.json")
    ap.add_argument("--images", type=Path, required=True, help="PCB_DATASET/images folder")
    ap.add_argument("--out", type=Path, default=ROOT / "samples")
    a = ap.parse_args()

    conf = float(json.loads(a.threshold.read_text())["chosen_conf"])
    test_boards = set(json.loads(a.split_summary.read_text())["boards"]["test"])
    recs = json.loads(a.preds.read_text())
    bad = sorted({board_id(Path(r["image"]).stem) for r in recs} - test_boards)
    if bad:
        print(f"error: predictions include non-test boards {bad}", file=sys.stderr)
        return 1
    paths = {p.name: p for p in a.images.rglob("*.jpg")}
    res = {r["image"]: analyse(r, conf) for r in recs}

    picks = []  # (kind, reason, image)
    for k, cname in enumerate(CLASSES):
        imgs = sorted(n for n, r in zip([r["image"] for r in recs], recs) if any(g["cls"] == cname for g in r["gt"]))
        med = statistics.median(res[n]["f1"] for n in imgs)
        n = min(imgs, key=lambda n: (abs(res[n]["f1"] - med), n))
        picks.append(("typical", f"{cname}: image F1 closest to the class median ({med:.2f})", n))
    names = sorted(res)
    fp = max(names, key=lambda n: (res[n]["n_fp"], n))
    fn = max(names, key=lambda n: (res[n]["n_fn"], n))
    loc = min((n for n in names if res[n]["mean_tp_iou"] is not None), key=lambda n: (res[n]["mean_tp_iou"], n))
    picks += [("failure", "most false positives on the test boards", fp),
              ("failure", "most missed boxes on the test boards", fn),
              ("failure", "lowest mean IoU of correct detections (loosest boxes)", loc)]

    out_dir = a.out / "test_boards"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    listing = []
    (a.out / "samples.json").unlink(missing_ok=True)
    for i, (kind, reason, n) in enumerate(picks, 1):
        r = res[n]
        title = (f"{n} (board {board_id(Path(n).stem)}, test) | conf >= {conf:.2f} | "
                 f"TP {r['n_tp']}  FP {r['n_fp']}  missed {r['n_fn']} | {kind}: {reason}")
        img = cv2.imread(str(paths[n]))
        fname = f"{i:02d}_{kind}_{Path(n).stem}.jpg"
        cv2.imwrite(str(out_dir / fname), render(img, r, title), [cv2.IMWRITE_JPEG_QUALITY, 85])
        listing.append({"file": f"test_boards/{fname}", "image": n, "kind": kind, "reason": reason,
                        "tp": r["n_tp"], "fp": r["n_fp"], "missed": r["n_fn"], "f1": round(r["f1"], 3),
                        "mean_tp_iou": None if r["mean_tp_iou"] is None else round(r["mean_tp_iou"], 3)})
        print(fname, {k: listing[-1][k] for k in ("tp", "fp", "missed", "mean_tp_iou")})
    (ROOT / "results" / "samples_A_test.json").write_text(json.dumps({"conf": conf, "source": str(a.preds.relative_to(ROOT)),
                                                    "match_iou": 0.5, "samples": listing}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
