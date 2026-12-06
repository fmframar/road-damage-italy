# The pipeline, step by step

This page explains each script in detail. For an overview of the project and the results,
see the [main README](../README.md).

All the commands are run from the **main folder** of the repository: the scripts read and
write the folders `data/` and `runs/` there (not on GitHub: too big, they are created by the
scripts). The notebook [`notebooks/pipeline_test.ipynb`](../notebooks/pipeline_test.ipynb) runs
all the steps on Colab or Kaggle and checks the result of each one (about 10 minutes on a GPU).

```bash
pip install -r requirements.txt
```

## Step 1: download the Rome dataset — `download_data.py`

```bash
python scripts/download_data.py
```

Asks the Zenodo API which files the dataset record contains, downloads them (`archive.zip`,
193.5 MB) and unzips them into `data/raw/`. If the file is already there **with the right
size**, the download is skipped; a half-downloaded file has the wrong size, so it is
downloaded again.

## Step 2: convert the labels and split the data — `prepare_data.py`

```bash
python scripts/prepare_data.py
```

Reads every label file, converts the boxes to YOLO format, splits the images into
train / val / test **by groups** and writes:

```
data/yolo/
├── images/train/  images/val/  images/test/    (.jpg)
├── labels/train/  labels/val/  labels/test/    (.txt, one line per box: class cx cy w h)
└── data.yaml                                   (folders + class names, read by YOLO)
```

**Conversion of one box.** The dataset gives the 4 corners; YOLO wants the center and the size.
The boxes are not rotated, so the min/max of the corners give the same rectangle:

```
original label:  0  0.582812 0.500000  0.626563 0.500000  0.626563 0.613889  0.582812 0.613889
                 class  x1 y1  x2 y2  x3 y3  x4 y4        (4 corners, normalized 0-1)
YOLO label:      0  0.604688 0.556944 0.043751 0.113889
                 class  cx cy  w h                         (center and size, normalized 0-1)
```

**The group split.** Every image gets a group from its file name (5-minute window for GoPro
frames with a timestamp, block of 20 for numbered frames, whole day for phone photos): 60 groups.
The groups are shuffled with a fixed seed (42) and fill train until 70% of the images, then val
until 85%, then test. A group is never split. Example with 100 images:

| Group (after shuffling) | Images | Already assigned | Goes to |
|---|---|---|---|
| A | 30 | 0 | train |
| B | 25 | 30 | train |
| C | 20 | 55 (< 70) | train (whole group, even if it ends at 75) |
| D | 10 | 75 (≥ 70, < 85) | val |
| E | 15 | 85 (≥ 85) | test |

## Step 3: the Czech test set — `download_rdd_czech.py` and `prepare_rdd_czech.py`

```bash
python scripts/download_rdd_czech.py        # asks "Continue? (y/n)" before downloading 13 GB
python scripts/prepare_rdd_czech.py
```

RDD2022 ([FigShare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547))
is a single 13.26 GB zip with one zip per country inside. `download_rdd_czech.py` downloads it,
takes out only `Czech.zip`, deletes the big file and unzips the Czech data into `data/rdd_czech/`.
If `data/Czech.zip` is already there, the download is skipped; `--yes` skips the question
(used in the notebook, where a checkbox gives the permission instead).

`prepare_rdd_czech.py` reads the Pascal VOC XML labels (box corners in **pixels**), divides them
by the image size and maps the classes: D00 (longitudinal crack), D10 (transverse crack) and
D20 (alligator crack) → `crack`; D40 → `pothole`. Only the RDD "train" folder has public
labels: its 2829 images become our test set in `data/rdd_czech_yolo/` (197 potholes,
1548 cracks, 1757 images without damage).

## Step 4: training — `train.py`

```bash
python scripts/train.py yolo11n_640 runs           # <experiment name> <output folder>
python scripts/train.py yolo11n_640 runs_test 3    # quick test: only 3 epochs (1-2 minutes on a GPU)
```

One dictionary `BASE` holds the settings shared by all the experiments (100 epochs maximum,
early stopping after 20 epochs without improvement on validation, 640 px images, batch 16,
seed 0), and one dictionary per experiment holds **only what it changes** (see the experiments
table in the [main README](../README.md#5-experiments)). The GPU is used if there is one.

Each run saves `weights/best.pt` (the epoch with the best validation mAP), `results.csv` and
`results.png` (metrics and losses at every epoch) and `args.yaml` (all the settings really used).
With a *relative* output folder (e.g. `runs`), Ultralytics 8.4 saves inside
`runs/detect/<output folder>/<experiment>/`; with an absolute one (e.g. `/kaggle/working/runs`,
used for the real trainings) exactly in `<output folder>/<experiment>/`.

The 7 experiments were trained on **Kaggle** (free T4 GPU, 30 h per week, 15-30 minutes per
experiment), because Colab stops long GPU sessions.

## Step 5: evaluation — `evaluate.py`

```bash
python scripts/evaluate.py runs                  # all the models
python scripts/evaluate.py runs yolo11n_640      # one model only (saved in a separate file)
```

Evaluates `best.pt` of every model on the **test** images of Rome and of the Czech Republic,
with the image size used in training, and saves `runs/test_results.csv`.

## Step 6: zero-shot baseline — `evaluate_zeroshot.py`

```bash
python scripts/evaluate_zeroshot.py
```

Runs YOLO-World (`yolov8s-worldv2.pt`) with 3 prompt sets, chooses the best one on the
validation split and evaluates it once on the test split:

| Prompt set | pothole | crack | manhole |
|---|---|---|---|
| simple | "pothole" | "crack" | "manhole" |
| descriptive (best) | "pothole in the road" | "crack in the asphalt" | "manhole cover" |
| synonyms | "hole in the road" | "road crack" | "sewer cover" |

## Step 7: speed and size — `benchmark.py`

```bash
python scripts/benchmark.py runs
```

For YOLO11n 640, YOLO11n 1280 and YOLO-World: parameters, GFLOPs, file size, and the time per
image (pre-processing, network, post-processing), one image at a time like in the app, on the
CPU and (if available) on the GPU. 50 test images are timed after 5 warm-up images. Saves
`runs/benchmark.csv`.

## Step 8: figures — `make_figures.py`

```bash
python scripts/make_figures.py runs/yolo11n_640/weights/best.pt 640
```

Makes the 3 figures in `figures/`: classical image processing (thresholding and Canny) on 3 Rome
test images, and true boxes (green) vs predictions (red) on 6 random test images of Rome and of
the Czech Republic.

## Step 9: the app — `app.py` (in the main folder)

```bash
python app.py
```

Starts the Gradio app and prints a public link. It needs the weights in `weights/` and the
example images in `examples/` (both in the repository).
