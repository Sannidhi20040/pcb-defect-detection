#!/usr/bin/env python3
"""Evaluate a trained model at full-image level on one split (test by default).

Modes
  full   whole boards at --imgsz (config A). Predictions come from the stock Ultralytics
         validator (model.val with save_txt/save_conf), so A's numbers are the validator's numbers.
         They are also re-scored with the code below and both are stored; they should agree.
  tiled  cut each board into --tile windows with --overlap-px, predict every window, shift boxes
         back to board coordinates and merge duplicates across windows (config B).

Scoring is identical for both modes and uses Ultralytics' own code: predictions are matched
to ground truth with DetectionValidator.match_predictions at IoU 0.50:0.95 and accumulated in
ultralytics.utils.metrics.DetMetrics, the object the validator itself fills. Per-class AP50,
AP50-95, precision and recall are read from that object. Precision and recall are reported at
the confidence that maximises mean F1, which is how Ultralytics reports them.

Merging tiled predictions (--merge, several allowed; chosen on val, then fixed for test):
  nms:<t>  class-wise NMS on IoU > t
  ios:<t>  class-wise NMS on intersection-over-smaller-box > t; also removes boxes cut off at
           a tile edge that sit inside a full box from the neighbouring tile

Outputs in --out:
  metrics_<run>_<split>.json   overall + per-class metrics, settings, timing, versions
  per_class_<run>_<split>.csv
  predictions_<run>_<split>.json   boxes with conf >= 0.01, for failure analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import list_images, read_yolo, tile_grid  # noqa: E402


# ---------------------------------------------------------------- prediction


def _to_np(r):
    b = r.boxes
    return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)


def predict_full(model, img, a):
    r = model.predict(img, imgsz=a.imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det, device=a.device, verbose=False)[0]
    return _to_np(r)


def predict_windows(model, img, a):
    """Raw per-window predictions shifted to board coordinates, before cross-window merging."""
    h, w = img.shape[:2]
    wins = tile_grid(w, h, a.tile, a.overlap_px)
    boxes, confs, clss = [], [], []
    for i in range(0, len(wins), a.batch):
        chunk = wins[i : i + a.batch]
        crops = [img[y0:y1, x0:x1] for x0, y0, x1, y1 in chunk]
        res = model.predict(crops, imgsz=a.tile, conf=a.conf, iou=a.iou, max_det=a.max_det, device=a.device, verbose=False)
        for (x0, y0, _, _), r in zip(chunk, res):
            b, c, k = _to_np(r)
            boxes.append(b + np.array([x0, y0, x0, y0], dtype=b.dtype))
            confs.append(c)
            clss.append(k)
    return np.concatenate(boxes), np.concatenate(confs), np.concatenate(clss)


def load_saved_preds(path: Path, w: int, h: int):
    """Read predictions written by model.val(save_txt=True, save_conf=True): cls xc yc w h conf (normalised)."""
    if not path.exists() or not path.read_text().strip():
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    a = np.loadtxt(path, ndmin=2)
    xc, yc, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1), a[:, 5], a[:, 0].astype(int)


def merge(boxes, confs, clss, method, thr, max_det):
    if len(boxes) == 0:
        return boxes, confs, clss
    if method == "nms":
        import torchvision

        keep = torchvision.ops.batched_nms(
            torch.from_numpy(boxes).float(), torch.from_numpy(confs).float(), torch.from_numpy(clss), thr
        ).numpy()
    else:  # ios: greedy, class-wise, intersection over the smaller box
        order = np.argsort(-confs)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        suppressed = np.zeros(len(boxes), bool)
        keep = []
        for i in order:
            if suppressed[i]:
                continue
            keep.append(i)
            same = (clss == clss[i]) & ~suppressed
            ix1 = np.maximum(boxes[i, 0], boxes[:, 0])
            iy1 = np.maximum(boxes[i, 1], boxes[:, 1])
            ix2 = np.minimum(boxes[i, 2], boxes[:, 2])
            iy2 = np.minimum(boxes[i, 3], boxes[:, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            ios = inter / np.maximum(np.minimum(area[i], area), 1e-9)
            suppressed |= same & (ios > thr)
        keep = np.array(keep, int)
    keep = keep[np.argsort(-confs[keep])][:max_det]
    return boxes[keep], confs[keep], clss[keep]


# ---------------------------------------------------------------- scoring


def score(samples, names: dict[int, str]):
    """samples: list of dicts with gt_cls, gt_xyxy, xyxy, conf, cls, name. Returns a filled DetMetrics."""
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import DetMetrics, box_iou

    iouv = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    m = DetMetrics(names=names)
    for s in samples:
        order = np.argsort(-s["conf"], kind="stable")  # match_predictions expects descending confidence
        pb, pc, pk = s["xyxy"][order], s["conf"][order], s["cls"][order]
        gk = s["gt_cls"]
        if len(gk) == 0 or len(pk) == 0:
            tp = np.zeros((len(pk), 10), bool)
        else:
            iou = box_iou(torch.from_numpy(s["gt_xyxy"]).float(), torch.from_numpy(pb).float())
            tp = DetectionValidator.match_predictions(iouv, torch.from_numpy(pk), torch.from_numpy(gk), iou).numpy()
        m.update_stats(
            {
                "tp": tp,
                "conf": pc,
                "pred_cls": pk.astype(float),
                "target_cls": gk.astype(float),
                "target_img": np.unique(gk).astype(float),
                "im_name": s["name"],
            }
        )
    m.process()
    return m


def metrics_to_dict(m, names: dict[int, str]) -> dict:
    """Read overall and per-class numbers from an Ultralytics DetMetrics object."""
    box = m.box
    mp, mr, map50, map5095 = (float(x) for x in box.mean_results())
    per_class = []
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = (float(x) for x in box.class_result(i))
        per_class.append(
            {
                "class": names[int(c)],
                "images": int(m.nt_per_image[int(c)]) if m.nt_per_image is not None else None,
                "instances": int(m.nt_per_class[int(c)]) if m.nt_per_class is not None else None,
                "precision": p,
                "recall": r,
                "AP50": ap50,
                "AP50-95": ap,
            }
        )
    return {
        "overall": {"precision": mp, "recall": mr, "mAP50": map50, "mAP50-95": map5095},
        "per_class": per_class,
    }


# ---------------------------------------------------------------- main


def write_outputs(out: Path, run: str, split: str, result: dict, preds: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"metrics_{run}_{split}.json").write_text(json.dumps(result, indent=2))
    pc = result["pipeline"]["per_class"]
    with open(out / f"per_class_{run}_{split}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["class", "images", "instances", "precision", "recall", "AP50", "AP50-95"])
        wr.writeheader()
        wr.writerows(pc)
        o = result["pipeline"]["overall"]
        wr.writerow({"class": "all", "precision": o["precision"], "recall": o["recall"], "AP50": o["mAP50"], "AP50-95": o["mAP50-95"]})
    (out / f"predictions_{run}_{split}.json").write_text(json.dumps(preds))
    ov = result["pipeline"]["overall"]
    print(f"[{run} / {split}] mAP50={ov['mAP50']:.4f} mAP50-95={ov['mAP50-95']:.4f} P={ov['precision']:.4f} R={ov['recall']:.4f}")
    for row in pc:
        print(f"    {row['class']:<16} n={row['instances']:<4} AP50={row['AP50']:.4f} AP50-95={row['AP50-95']:.4f} "
              f"P={row['precision']:.4f} R={row['recall']:.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="full-image data.yaml from prepare_data.py")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--mode", choices=["full", "tiled"], required=True)
    ap.add_argument("--run", required=True, help="name used in output files, e.g. A or B")
    ap.add_argument("--imgsz", type=int, default=1280, help="full mode: inference size")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap-px", type=int, default=192)
    ap.add_argument("--merge", nargs="+", default=["nms:0.5"], help="tiled mode: one or more method:threshold")
    ap.add_argument("--conf", type=float, default=0.001, help="same as the Ultralytics validator default")
    ap.add_argument("--iou", type=float, default=0.7, help="per-window NMS IoU, Ultralytics validator default")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--warmup", type=int, default=2, help="images excluded from timing")
    ap.add_argument("--out", type=Path, default=Path("results/eval"))
    a = ap.parse_args()

    from ultralytics import YOLO, __version__ as ul_version

    data = yaml.safe_load(a.data.read_text())
    root = Path(data["path"])
    names = data["names"] if isinstance(data["names"], dict) else dict(enumerate(data["names"]))
    names = {int(k): v for k, v in names.items()}
    images = list_images(root / data[a.split])
    model = YOLO(str(a.weights))

    variants = [("full", None)] if a.mode == "full" else [(m.split(":")[0], float(m.split(":")[1])) for m in a.merge]
    raw, times = [], []
    for i, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_cls, gt_xyxy = read_yolo(root / "labels" / a.split / f"{img_path.stem}.txt", w, h)
        if a.device not in ("cpu", "mps") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        pred = predict_full(model, img, a) if a.mode == "full" else predict_windows(model, img, a)
        if a.mode == "tiled":  # time the first merge variant as part of inference
            merge(*pred, variants[0][0], variants[0][1], a.max_det)
        if a.device not in ("cpu", "mps") and torch.cuda.is_available():
            torch.cuda.synchronize()
        if i >= a.warmup:
            times.append((time.perf_counter() - t) * 1000)
        raw.append({"name": img_path.name, "w": w, "h": h, "gt_cls": gt_cls, "gt_xyxy": gt_xyxy, "pred": pred})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(images)} images")

    validator_block = None
    if a.mode == "full":
        import shutil

        vdir = a.out / "_val" / f"{a.run}_{a.split}"
        shutil.rmtree(vdir, ignore_errors=True)
        vm = YOLO(str(a.weights)).val(
            data=str(a.data), split=a.split, imgsz=a.imgsz, batch=a.batch, conf=a.conf, iou=a.iou,
            max_det=a.max_det, device=a.device, plots=False, verbose=False, save_txt=True, save_conf=True,
            project=str(vdir.parent.resolve()), name=vdir.name, exist_ok=True,
        )
        validator_block = metrics_to_dict(vm, names)
        for r in raw:  # replace our own predictions with the validator's, so A is scored on exactly those
            r["pred"] = load_saved_preds(vdir / "labels" / f"{Path(r['name']).stem}.txt", r["w"], r["h"])

    env = {
        "ultralytics": ul_version,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": a.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "machine": platform.platform(),
    }
    for method, thr in variants:
        samples, preds = [], []
        for r in raw:
            b, c, k = r["pred"] if method == "full" else merge(*r["pred"], method, thr, a.max_det)
            samples.append({"name": r["name"], "gt_cls": r["gt_cls"], "gt_xyxy": r["gt_xyxy"], "xyxy": b, "conf": c, "cls": k})
            sel = c >= 0.01
            preds.append({
                "image": r["name"], "width": r["w"], "height": r["h"],
                "gt": [{"cls": names[int(gc)], "xyxy": [round(float(v), 1) for v in gb]} for gc, gb in zip(r["gt_cls"], r["gt_xyxy"])],
                "pred": [{"cls": names[int(pk)], "conf": round(float(pc), 4), "xyxy": [round(float(v), 1) for v in pb]}
                         for pb, pc, pk in zip(b[sel], c[sel], k[sel])],
            })
        run = a.run if method == "full" else f"{a.run}_{method}{thr:g}"
        result = {
            "run": run,
            "split": a.split,
            "n_images": len(images),
            "weights": str(a.weights),
            "settings": {
                "mode": a.mode, "imgsz": a.imgsz if a.mode == "full" else a.tile, "tile": a.tile if a.mode == "tiled" else None,
                "overlap_px": a.overlap_px if a.mode == "tiled" else None, "merge": None if method == "full" else f"{method}:{thr:g}",
                "conf": a.conf, "nms_iou": a.iou, "max_det": a.max_det,
            },
            "pipeline": metrics_to_dict(score(samples, names), names),
            "ultralytics_validator": validator_block,
            "timing_ms_per_image": {
                "median": float(np.median(times)) if times else None,
                "mean": float(np.mean(times)) if times else None,
                "n_timed": len(times),
                "note": "wall time of model.predict per board incl. tiling and merging, one board at a time, FP32, "
                        "excludes JPEG decode",
            },
            "env": env,
        }
        write_outputs(a.out, run, a.split, result, preds)
    if validator_block:
        v, p = validator_block["overall"], result["pipeline"]["overall"]
        print(f"  re-scoring check vs model.val(): mAP50 {v['mAP50']:.4f} vs {p['mAP50']:.4f}, "
              f"mAP50-95 {v['mAP50-95']:.4f} vs {p['mAP50-95']:.4f}")
        if abs(v["mAP50-95"] - p["mAP50-95"]) > 1e-3:
            print("  WARNING: re-scored metrics differ from model.val(); check the Ultralytics version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
