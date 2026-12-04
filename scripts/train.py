"""Step 4: fine-tune YOLO11n on the Rome dataset (one experiment at a time).

Usage:   python scripts/train.py <experiment name> [output folder] [epochs]
Example: python scripts/train.py yolo11n_640 /kaggle/working/runs
Quick test (3 epochs, 1-2 minutes on a GPU, only to check that training works):
         python scripts/train.py yolo11n_640 runs_test 3
Input:   data/yolo/data.yaml (made by step 2)
Result:  <output folder>/<experiment name>/weights/best.pt  (+ results.csv, results.png, args.yaml)
         (with a relative output folder, Ultralytics 8.4 puts it inside runs/detect/)

Every experiment changes ONE thing with respect to "yolo11n_640",
so that a difference in the results can be explained by that one change.
Training was run on Kaggle (free T4 GPU): about 15-30 minutes per experiment.
"""
import sys

import torch
from ultralytics import YOLO

# use the GPU if there is one, otherwise the CPU (much slower, fine only for the quick test)
if torch.cuda.is_available():
    DEVICE = 0                       # first GPU
else:
    DEVICE = "cpu"
    print("WARNING: no GPU found, training on the CPU (very slow)")

# ---------- Part 1: the settings shared by all the experiments ----------
BASE = {
    "data": "data/yolo/data.yaml",   # Rome dataset (train/val/test split by groups)
    "epochs": 100,                   # maximum number of epochs
    "patience": 20,                  # stop if the val mAP does not improve for 20 epochs
    "imgsz": 640,                    # images are resized to 640 px (longest side)
    "batch": 16,                     # 16 images per training step
    "device": DEVICE,                # GPU (0) or "cpu", chosen above
    "seed": 0,                       # same random choices in every run
}

# ---------- Part 2: what each experiment CHANGES with respect to BASE ----------
# Data augmentation = random changes applied to each training image at every epoch,
# so the network never sees exactly the same picture twice.
# Ultralytics ALREADY uses augmentation by default:
#   colour (hsv_h=0.015, hsv_s=0.7, hsv_v=0.4), shift (translate=0.1), zoom (scale=0.5),
#   left-right flip (fliplr=0.5), mosaic of 4 images (mosaic=1.0)
EXPERIMENTS = {
    # main model: COCO weights, every layer trained, default augmentation
    "yolo11n_640": {},

    # bigger input: small damage = more pixels (smaller batch to fit in the GPU memory)
    "yolo11n_1280": {"imgsz": 1280, "batch": 8},

    # same network but random weights (no COCO pretraining): see the model file in Part 3
    "yolo11n_scratch": {},

    # COCO weights, the backbone (layers 0-10) is frozen: only neck and head are trained
    "yolo11n_frozen": {"freeze": 11},

    # no data augmentation at all
    "yolo11n_noaug": {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
                      "translate": 0.0, "scale": 0.0, "fliplr": 0.0, "mosaic": 0.0},

    # weaker colour, shift and zoom, no mosaic (hue and flip unchanged)
    "yolo11n_lightaug": {"hsv_s": 0.35, "hsv_v": 0.2,
                         "translate": 0.05, "scale": 0.25, "mosaic": 0.0},

    # stronger: more brightness change (sun/shadows), small rotation (camera not level),
    # more zoom (damage near and far), mixup (10% of images blended with another one)
    "yolo11n_strongaug": {"hsv_v": 0.7, "degrees": 5.0, "scale": 0.7, "mixup": 0.1},
}


# ---------- Part 3: read the command line and train ----------
name = sys.argv[1]                       # e.g. "yolo11n_640"
if len(sys.argv) > 2:
    project = sys.argv[2]                # output folder given by the user
else:
    project = "runs"                     # default output folder

# ".pt" file = network + COCO weights, ".yaml" file = network only (random weights)
if name == "yolo11n_scratch":
    model_file = "yolo11n.yaml"
else:
    model_file = "yolo11n.pt"

# start from BASE, then overwrite it with the changes of this experiment
settings = dict(BASE)                    # a copy, so BASE is not modified
settings.update(EXPERIMENTS[name])       # e.g. {"imgsz": 1280, "batch": 8} replaces 640 and 16
if len(sys.argv) > 3:
    settings["epochs"] = int(sys.argv[3])   # quick test with few epochs
print("Experiment:", name, "| model file:", model_file)
print("Settings:", settings)

model = YOLO(model_file)
model.train(
    project=project,                     # parent folder of the results
    name=name,                           # results go to <project>/<name>
    exist_ok=True,                       # overwrite the folder if it already exists
    **settings,                          # "**" unpacks the dictionary: {"imgsz": 640} becomes imgsz=640
)
