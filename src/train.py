#!/usr/bin/env python3
"""Train YOLOv8s on the PCB data with one of two fixed configurations.

  A  full boards, imgsz 1280   (data = prepare_data.py output)
  B  640 px tiles, imgsz 640   (data = tile.py output)

Everything except data and image size is identical between A and B (model, optimizer,
learning rate, augmentation, seed), so the comparison isolates the input resolution
strategy. The optimizer is fixed to SGD because Ultralytics' optimizer="auto" picks
AdamW or SGD depending on the iteration count, which would differ between A and B.

The best checkpoint is chosen on the val split by Ultralytics' fitness (mAP50-95 in the
pinned version). The test split is not used here.

--deadline (a Unix time) is a safety stop for batch jobs with a fixed time budget: after each
epoch, if the next epoch is not expected to finish before the deadline, training stops early,
the usual final validation of best.pt still runs, and train_meta.json records
"stopped_by_deadline": true. Without --deadline the run follows --epochs and --patience only.

Outputs copied to <out>/<name>/: best.pt, results.csv, args.yaml, results.png, train_meta.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

PRESETS = {
    "A": {"imgsz": 1280, "batch": 8, "epochs": 150},
    "B": {"imgsz": 640, "batch": 16, "epochs": 100},
}
COMMON_HYP = {
    "optimizer": "SGD",
    "lr0": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "flipud": 0.5,  # boards have no preferred up/down orientation
    "fliplr": 0.5,
    "deterministic": True,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=sorted(PRESETS), required=True)
    ap.add_argument("--data", type=Path, required=True, help="data.yaml for this config")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0", help="'0' for the first GPU, 'mps' or 'cpu'")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="ram", help="ram, disk or false")
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--name", help="run name (default: config_A / config_B)")
    ap.add_argument("--out", type=Path, default=Path("results/train"))
    ap.add_argument("--deadline", type=float, help="Unix time; stop after the last epoch expected to finish before it")
    args = ap.parse_args()

    from ultralytics import YOLO, __version__ as ul_version
    import torch

    cfg = dict(PRESETS[args.config])
    for k in ("imgsz", "batch", "epochs"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    name = args.name or f"config_{args.config}"
    cache = False if str(args.cache).lower() in {"false", "0", "none"} else args.cache

    model = YOLO(args.model)
    t0 = time.time()
    guard = {"stopped_by_deadline": False, "last_end": t0, "longest_epoch_s": 0.0}
    if args.deadline:
        def deadline_guard(trainer):
            now = time.time()
            guard["longest_epoch_s"] = max(guard["longest_epoch_s"], now - guard["last_end"])
            guard["last_end"] = now
            if not trainer.stop and now + guard["longest_epoch_s"] > args.deadline:
                trainer.stop = True
                guard["stopped_by_deadline"] = True
                print(f"Deadline guard: stopping after epoch {trainer.epoch + 1}; "
                      f"{(args.deadline - now) / 60:.0f} min left, longest epoch {guard['longest_epoch_s'] / 60:.1f} min")

        model.add_callback("on_fit_epoch_end", deadline_guard)
    model.train(
        data=str(args.data.resolve()),
        **cfg,
        **COMMON_HYP,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
        cache=cache,
        project=str(args.project.resolve()),
        name=name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    wall = time.time() - t0

    trainer = model.trainer
    run_dir = Path(trainer.save_dir)
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("results.csv", "args.yaml", "results.png"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, out / f)
    best = run_dir / "weights" / "best.pt"
    shutil.copy2(best, out / "best.pt")

    gpu = None
    if torch.cuda.is_available() and str(args.device) not in {"cpu", "mps"}:
        gpu = torch.cuda.get_device_name(int(str(args.device).split(",")[0]))
    meta = {
        "config": args.config,
        "data": str(args.data),
        "model": args.model,
        **cfg,
        **COMMON_HYP,
        "patience": args.patience,
        "seed": args.seed,
        "epochs_completed": trainer.epoch + 1,
        "best_epoch": trainer.stopper.best_epoch,
        "best_fitness_val_mAP50_95": float(trainer.stopper.best_fitness or 0.0),
        "train_wall_time_s": round(wall, 1),
        "deadline_unix": args.deadline,
        "stopped_by_deadline": guard["stopped_by_deadline"],
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "workers": args.workers,
        "gpu": gpu,
        "ultralytics": ul_version,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
