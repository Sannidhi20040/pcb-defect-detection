# PCB defect detection with YOLOv8

Detecting six kinds of defects on bare printed circuit boards with a YOLOv8s model, evaluated on boards the model never saw during training. This is the second version of the project. The first version had broken labels and misread metrics (described below), and everything here was redone from scratch.

Every number in this README is copied from a file in [`results/`](results/) written by the evaluation scripts. The Kaggle run that produced them used commit `8afa62b` ([`results/code_commit.txt`](results/code_commit.txt)).

## Problem

Given a photo of a bare PCB, find each defect, draw a box around it and name its type. The six types are missing hole, mouse bite, open circuit, short, spur and spurious copper. The defects are small compared with the board: in the test set the median box is 80 x 78 pixels on boards of 2240 x 2016 and 2282 x 2248 pixels ([`results/label_check/yolo_full_report_1280.txt`](results/label_check/yolo_full_report_1280.txt)).

## Dataset

The PKU PCB defect dataset, published by researchers at Peking University and distributed on Kaggle ([akhatova/pcb-defects](https://www.kaggle.com/datasets/akhatova/pcb-defects)):

> Weibo Huang and Peng Wei. A PCB dataset for defects detection and classification. arXiv:1901.08204, 2019. https://arxiv.org/abs/1901.08204

I used the 693 original images and their Pascal VOC XML annotations (2953 boxes). The `rotation/` folder holds rotated copies of the same images and was left out, because copies of a test image in the training set would leak. The defects in this dataset are synthetic: they were added digitally to photos of 10 defect-free source boards (board IDs 01 and 04 to 12, the first part of each file name).

## What the first version got wrong

The first version (kept in [`legacy/`](legacy/) for the record) reported results that did not mean anything, for two reasons:

1. **The labels were made up.** The conversion function never read the XML files. For every image it wrote one box near the centre (offset by up to 5%), with random width and height between 50% and 65% of the image, and gave it the class of the folder the image came from. The model learned to draw one large box in the middle of each board.
2. **The metrics were read from the wrong columns.** YOLOv5 pads the column names in `results.csv` with spaces. The notebook looked up names with the wrong number of spaces, got nothing back, and fell back to zero for precision, recall and mAP50. The one value it did find was taken from the last epoch rather than the best one.

## What changed

- Labels are converted from the XML boxes ([`src/prepare_data.py`](src/prepare_data.py)) and checked by [`scripts/check_labels.py`](scripts/check_labels.py), which reports box sizes, flags malformed boxes and draws samples.
- The data is split by board, not by image (next section).
- Metrics are computed by one evaluation script ([`src/evaluate.py`](src/evaluate.py)) using Ultralytics' own matching and AP code, on whole boards, for every model. For model A it also stores the Ultralytics validator's numbers as a cross-check; they agree (see the "model.val check" rows below).
- All choices (best epoch, tile merge method, A or B, confidence threshold) are made on the val board. The test boards are used once, at the end.
- The training job runs as a single notebook ([`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb)) with pinned `ultralytics==8.4.200`, fixed seeds and recorded timings.

## Split: whole boards held out

Because the defects were added to a small number of source boards, a random image-level split puts the same board in training and test, and the test score then measures how well the model knows that board. The split here holds out whole boards ([`results/data_prepare_summary.json`](results/data_prepare_summary.json)):

| split | boards | images | boxes |
|---|---|---|---|
| train | 01, 05, 06, 07, 08, 09, 12 | 481 | 2130 |
| val | 04 | 120 | 358 |
| test | 10, 11 | 92 | 465 |

The test boards were never seen in training and never used for any choice. Every board contains all six defect types.

## Two configurations

Both use YOLOv8s pretrained on COCO, SGD (lr0 0.01, momentum 0.937), the same augmentation, seed 0, and early stopping with patience 40 on val mAP50-95 (for B, measured on val tiles) ([`src/train.py`](src/train.py)).

- **A: whole boards at imgsz 1280.** Each board is resized so its long side is 1280 pixels. Batch 8, up to 150 epochs.
- **B: 640 x 640 tiles at native resolution.** Boards are cut into overlapping tiles (192 px overlap, [`src/tile.py`](src/tile.py)); tiles without defects are kept at 0.25 per tile with defects. Batch 16, up to 100 epochs. For evaluation, B predicts every tile of a board, shifts the boxes back to board coordinates and merges duplicates across tiles. Two merge methods were compared on val ([`results/merge_choice.json`](results/merge_choice.json)) and class-wise NMS at IoU 0.5 was used on test.

Both were trained at the same time on Kaggle, one per Tesla T4 GPU ([`results/timings.json`](results/timings.json), [`results/train/config_A/train_meta.json`](results/train/config_A/train_meta.json), [`results/train/config_B/train_meta.json`](results/train/config_B/train_meta.json)):

| config | epochs run | best epoch | training wall time |
|---|---|---|---|
| A | 68 | 28 | 1826 s |
| B | 71 | 31 | 5160 s |

Both stopped by early stopping, not by the time limit.

## Results

From [`results/summary.md`](results/summary.md). mAP50 and mAP50-95 are scored on whole boards. Precision and recall are reported at the confidence that maximises mean F1 over classes, which is how Ultralytics reports them. The "ms/board" column is explained under [Speed](#speed).

| run | split | images | mAP50 | mAP50-95 | precision | recall | ms/board (median) | device |
|---|---|---|---|---|---|---|---|---|
| A | val | 120 | 0.888 | 0.441 | 0.928 | 0.898 | 49 | Tesla T4 |
| A (model.val check) | val | 120 | 0.888 | 0.442 | 0.928 | 0.898 | | |
| B_ios0.5 | val | 120 | 0.794 | 0.385 | 0.852 | 0.871 | 449 | Tesla T4 |
| B_nms0.5 | val | 120 | 0.810 | 0.392 | 0.783 | 0.906 | 449 | Tesla T4 |
| A | test | 92 | 0.902 | 0.417 | 0.876 | 0.920 | 56 | Tesla T4 |
| A (model.val check) | test | 92 | 0.902 | 0.417 | 0.876 | 0.920 | | |
| B_nms0.5 | test | 92 | 0.900 | 0.377 | 0.831 | 0.954 | 300 | Tesla T4 |

Model A was selected because it had the higher val mAP50-95 (0.441 against 0.392 for B with NMS merging; [`results/selected_model.json`](results/selected_model.json)).

### Per-class test metrics: A

| class | images | instances | AP50 | AP50-95 | precision | recall |
|---|---|---|---|---|---|---|
| Missing_hole | 15 | 75 | 0.886 | 0.300 | 0.932 | 0.910 |
| Mouse_bite | 15 | 76 | 0.950 | 0.492 | 0.955 | 0.895 |
| Open_circuit | 16 | 81 | 0.941 | 0.486 | 0.940 | 0.914 |
| Short | 15 | 76 | 0.894 | 0.338 | 0.954 | 0.882 |
| Spur | 15 | 75 | 0.747 | 0.325 | 0.491 | 0.933 |
| Spurious_copper | 16 | 82 | 0.995 | 0.564 | 0.983 | 0.988 |

### Per-class test metrics: B (NMS merge)

| class | images | instances | AP50 | AP50-95 | precision | recall |
|---|---|---|---|---|---|---|
| Missing_hole | 15 | 75 | 0.751 | 0.164 | 0.782 | 0.867 |
| Mouse_bite | 15 | 76 | 0.944 | 0.434 | 0.901 | 0.959 |
| Open_circuit | 16 | 81 | 0.904 | 0.450 | 0.784 | 0.988 |
| Short | 15 | 76 | 0.909 | 0.351 | 0.840 | 0.934 |
| Spur | 15 | 75 | 0.912 | 0.361 | 0.807 | 0.973 |
| Spurious_copper | 16 | 82 | 0.979 | 0.502 | 0.873 | 1.000 |

### How to read these numbers

- **Small evaluation set.** Val is one board and test is two boards. A and B have almost the same test mAP50 (0.902 and 0.900), and differences of this size are not meaningful. The val choice of A rests on mAP50-95, where the gap is larger, but it is still one board.
- **Results vary by board.** On the val board, model A's Short class has AP50 0.525 and AP50-95 0.152 ([`results/eval/per_class_A_val.csv`](results/eval/per_class_A_val.csv)), while on the test boards Short has AP50 0.894. A single board can make a class look much worse or better than it is.
- **Per class, neither model is better everywhere.** On test, A is weaker on Spur (precision 0.491, many false positives) and B is weaker on Missing_hole (AP50-95 0.164).
- **Tile scores overstate B.** During training, B's best val mAP50-95 measured on tiles was 0.468 ([`train_meta.json`](results/train/config_B/train_meta.json)). Measured on whole val boards after merging the tiles, it is 0.392. Part of the reason is that the tile val set keeps only 190 of 4279 empty tiles ([`results/data_tile_summary.json`](results/data_tile_summary.json)), so most of the background where false positives can appear is not scored. Tile scores should not be compared with whole-board scores.
- **mAP50-95 is much lower than mAP50** for both models. The boxes find the defects but are often loose; Missing_hole in particular has AP50 0.886 but AP50-95 0.300 for A.

## Confidence threshold for inference

The evaluation above scores predictions at every confidence. For [`inference.py`](inference.py) a single threshold is needed, so I chose it on the val board only with [`scripts/choose_threshold.py`](scripts/choose_threshold.py), which refuses to run on test images. It keeps the threshold with the highest F1 over all val boxes (correct means same class and IoU at least 0.5). Result ([`results/threshold_A_val.json`](results/threshold_A_val.json)): confidence 0.52, val precision 0.931, recall 0.869, F1 0.899.

This was run with model A's weights on an Apple M3 Mac (MPS). As a cross-check the script also scores val mAP on that machine: mAP50 0.874 and mAP50-95 0.438, against 0.888 and 0.441 from the Kaggle validator. The difference most likely comes from `model.predict` and the Ultralytics validator preparing images differently (square letterbox against rectangular batches) and from the different hardware.

The choice is not sensitive within a narrow band, but it has a sharp lower edge. On the Mac predictions ([`results/threshold_A_val.json`](results/threshold_A_val.json)), F1 stays between 0.896 and 0.899 for thresholds from 0.51 to 0.56. Below that it drops sharply: at 0.51 there are 27 false positives on the val board, and at 0.50 there are 124, with F1 falling to 0.792. The Kaggle validator's val predictions ([`results/eval/predictions_A_val.json`](results/eval/predictions_A_val.json)) have almost no boxes between confidence 0.35 and 0.55, so exactly where the drop falls depends on the hardware, while 0.52 sits in a safe range in both. The threshold should therefore not be lowered below 0.51.

## Samples from the test boards

[`samples/test_boards/`](samples/test_boards/) shows model A's test predictions at the 0.52 threshold next to the ground truth, with native-resolution crops. Six images are picked by a fixed rule (per class, the image with median F1) and three are failure cases ([`samples/README.md`](samples/README.md); counts in [`results/samples_A_test.json`](results/samples_A_test.json)):

- Most false positives: [`07_failure_10_spur_02.jpg`](samples/test_boards/07_failure_10_spur_02.jpg). Four spurs are found and one is missed, but the model also marks three normal copper shapes or duplicate boxes as spurs.
- Most missed boxes: [`08_failure_10_short_05.jpg`](samples/test_boards/08_failure_10_short_05.jpg). Two shorts are found, three are missed and two false positives are added.
- Loosest boxes: [`09_failure_10_missing_hole_03.jpg`](samples/test_boards/09_failure_10_missing_hole_03.jpg). The correct detections have a mean IoU of 0.582 with the ground truth ([`results/samples_A_test.json`](results/samples_A_test.json)).

![Spur false positives on test board 10](samples/test_boards/07_failure_10_spur_02.jpg)

## Speed

Median wall time per board for `model.predict` on one board at a time, FP32, on a Tesla T4 (Kaggle), excluding JPEG decoding ([`results/eval/metrics_A_test.json`](results/eval/metrics_A_test.json) and the other `metrics_*.json` files):

| model | val board 04 (3056 x 2464) | test boards 10, 11 |
|---|---|---|
| A (one 1280 px pass) | 49 ms | 56 ms |
| B (tiles, then merge) | 449 ms | 300 ms |

B is slower because a board is cut into many 640 px tiles; the val board is the largest, so it has the most tiles. These numbers are for this GPU and this batch size only.

## Limitations

- The defects are synthetic and were added to only 10 source boards. Performance on real manufacturing defects, other board designs, other cameras or other lighting is unknown.
- One val board and two test boards make every number above noisy. A different choice of held-out boards would give different numbers.
- Boxes are often loose (mAP50-95 0.417 for A on test), so the model is better at finding a defect than at outlining it precisely.
- Spur false positives: at the val-chosen threshold, model A marks some normal copper shapes on board 10 as spurs.
- Only one training seed was run per configuration, so the effect of training randomness is not measured.

## Reproduce

Training and evaluation (about 1.6 hours on Kaggle T4 x2 for this run):

1. Open [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) on Kaggle (upload the file; it is stored in Git LFS). Add the `akhatova/pcb-defects` dataset, choose GPU T4 x2 or P100, turn Internet on.
2. Save Version, then Save & Run All. The notebook clones this repository, checks the labels, prepares and splits the data, tiles it, trains A and B, chooses on val, evaluates on test and writes `results.zip`.

Locally, with Python 3.10 or later:

```bash
pip install -r requirements.txt
```

```bash
python src/prepare_data.py --src path/to/PCB_DATASET --out data/full
```

The threshold script needs the model A weights in `models/` first (see [Use the model](#use-the-model)).

```bash
python scripts/choose_threshold.py --weights models/pcb_defect_yolov8s_A.pt --data data/full/data.yaml
```

```bash
python scripts/make_samples.py --images path/to/PCB_DATASET/images
```

## Use the model

Download `pcb_defect_yolov8s_A.pt` from the [v2.0 release](https://github.com/Sannidhi20040/pcb-defect-detection/releases/tag/v2.0) into `models/`, then:

```bash
python inference.py path/to/board.jpg --out runs/inference
```

It writes annotated images and a `predictions.json` with class, confidence and box for each detection. It reports detections only and does not grade boards as pass or fail.

## Repository layout

- `src/`: data preparation, tiling, training, evaluation, summary
- `scripts/`: label checker, threshold choice, sample images
- `notebooks/kaggle_train.ipynb`: the end-to-end training and evaluation job
- `results/`: every metric file used in this README
- `samples/`: test-board predictions next to ground truth
- `models/`: where the downloaded weights go (not in git)
- `legacy/`: the first version, kept for the record

## License

MIT, see [LICENSE](LICENSE). The PKU PCB dataset has its own terms; see the dataset page.
