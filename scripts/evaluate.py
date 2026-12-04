"""Step 5: evaluate the trained models on the two TEST sets.
  - rome:  test split of the Rome dataset (same domain as training)
  - czech: RDD2022 Czech images (another country = domain shift)

Usage:   python scripts/evaluate.py <runs folder> [model name]
Example: python scripts/evaluate.py /content/drive/MyDrive/road-damage/runs_kaggle
         python scripts/evaluate.py /content/drive/MyDrive/road-damage/runs_kaggle yolo11n_640   (one model only)
Input:   <runs folder>/<model name>/weights/best.pt (step 4), data/yolo/ (step 2), data/rdd_czech_yolo/ (step 3)
Result:  a table printed on screen and saved as <runs folder>/test_results.csv
"""
import sys

import pandas as pd
from ultralytics import YOLO

CLASSES = ["pothole", "crack", "manhole"]

# model name -> image size used during training (we test with the same size)
MODELS = {
    "yolo11n_640": 640,          # main model
    "yolo11n_1280": 1280,        # higher resolution
    "yolo11n_frozen": 640,       # frozen backbone
    "yolo11n_scratch": 640,      # no COCO pretraining
    "yolo11n_noaug": 640,        # no augmentation
    "yolo11n_lightaug": 640,     # light augmentation
    "yolo11n_strongaug": 640,    # strong augmentation
}

# test set name -> dataset description file
TEST_SETS = {
    "rome": "data/yolo/data.yaml",
    "czech": "data/rdd_czech_yolo/data.yaml",
}

# ---------- Part 1: read the command line ----------
if len(sys.argv) > 1:
    RUNS = sys.argv[1]                       # folder with one sub-folder per trained model
else:
    RUNS = "runs"
OUTPUT = RUNS + "/test_results.csv"

if len(sys.argv) > 2:                        # a model name was given: evaluate only that one
    name = sys.argv[2]
    MODELS = {name: MODELS[name]}
    OUTPUT = RUNS + "/test_results_" + name + ".csv"   # do not overwrite the full table

# ---------- Part 2: evaluate every model on every test set ----------
rows = []
for model_name, imgsz in MODELS.items():
    model = YOLO(RUNS + "/" + model_name + "/weights/best.pt")   # best epoch on validation

    for test_name, data in TEST_SETS.items():
        print("Evaluating", model_name, "on", test_name, "...")
        # split="test": use the TEST images (never used for training or for choosing the epoch)
        metrics = model.val(data=data, split="test", imgsz=imgsz, verbose=False, plots=False)

        row = {"model": model_name, "test": test_name}
        # AP50 of each class that has labels in this test set
        # (Czech has no manhole labels, so manhole is missing there)
        # ap_class_index = [0, 1, 2] (class numbers), ap50 = [AP of class 0, AP of class 1, ...]
        for cls, ap in zip(metrics.box.ap_class_index, metrics.box.ap50):
            row[CLASSES[cls]] = ap
        row["mAP50"] = metrics.box.map50     # mean of the AP50 of the classes above
        row["mAP50-95"] = metrics.box.map    # same, averaged over IoU 0.50, 0.55, ..., 0.95
        rows.append(row)

# ---------- Part 3: table ----------
table = pd.DataFrame(rows)

# Fair comparison between Rome and Czech: mean AP50 over the 2 shared classes only
table["mAP50 (pothole+crack)"] = table[["pothole", "crack"]].mean(axis=1)

print()
print(table.round(3).to_string(index=False))
table.to_csv(OUTPUT, index=False)
print()
print("Saved to", OUTPUT)
