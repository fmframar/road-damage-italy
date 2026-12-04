# Road Damage Detection on Italian Roads

Detecting **potholes, cracks and manholes** in images from a low-cost dashboard camera,
with a YOLO11n network fine-tuned on a dataset collected in Rome.

Course project, CSCI 4052U Machine Learning II, Ontario Tech University (Fall 2026).

- **Run the app on Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fmframar/road-damage-italy/blob/main/notebooks/demo.ipynb) — run all the cells, then open the public `.gradio.live` link
- **Video presentation:** *(link — TODO)*
- **Slides (PDF):** *(link — TODO)*

---

## 1. The problem

**Why it matters.** Road damage is a real problem in many Italian cities, and Rome is the
best-known case. Between 2020 and 2021 the city's reporting system collected about
**11,000 reports of damaged road surface**
([ACOS, Roma Capitale](https://www.agenzia.roma.it/documenti/schede/sinistri_e_risarcimenti_danni_da_mancata_manutenzione_stradale_def.pdf)),
and every year **300 to 600 road works** are opened only to repair the asphalt
([Avvenire, 2026](https://www.avvenire.it/economia/motori/roma-migliora-ma-resta-la-capitale-delle-buche_103734)).
The situation is improving, but Rome is still described as Italy's "capital of potholes".
This is why the project uses a dataset of road images collected in Rome.

Today, in Italy as elsewhere, potholes are found by people. In Oshawa (Ontario), where this
project was developed, residents report them through the city's online service
([Service Oshawa – Report Pothole](https://oshawa.ca/en/transportation-parking/road-maintenance.aspx))
or by phone, and Ontario cities must also patrol their roads and repair potholes within the
times set by the provincial *Minimum Maintenance Standards*. Both ways depend on someone
noticing the damage and describing where it is.

**Goal.** A camera on a vehicle that drives around the city every day (a bus, a garbage truck)
could find road damage **automatically**: given a road image, find every **pothole**,
**crack** and **manhole** and draw a box around it (object detection). Manholes are not damage,
but they are included on purpose: a dark round shape on the asphalt is exactly what a detector
could confuse with a pothole. With a video, the same damage must be counted only once
(tracking), to answer the question a city really has: *how many potholes are there in this street?*

**Why classical image processing is not enough.** A pothole is darker than the asphalt
and a crack is a thin edge, so the obvious classical approach is to look for dark pixels
(thresholding) or for edges (Canny). The figure shows what happens on real images:
shadows of buildings and cars are darker than any pothole, road markings, cars and trees
give more edges than the damage, and a manhole gives the same response as a pothole,
while a thin crack can give no response at all. These methods react to **contrast**,
not to **what the object is**, and in real driving conditions (sun, shadows, wet asphalt,
different cameras) no fixed threshold works.

![Classical image processing: thresholding and Canny edges on three Rome test images](figures/classical_baseline.png)

**The neural network approach.** A convolutional neural network does not use rules
written by hand: it **learns** what a pothole, a crack and a manhole look like from
thousands of labelled examples, including the context around them (a shadow has the shape
of the object that casts it, a manhole is round and regular, a pothole has broken edges).
We use **YOLO11n**, a small and fast object detector pretrained on COCO, and fine-tune it
on images of Italian roads.

**Questions the project answers.**
1. Is fine-tuning needed, or can a general model that understands text (YOLO-World) find road damage on its own?
2. How much do COCO pretraining, image resolution and data augmentation help?
3. Is the model fast enough for a car without a GPU?
4. Does a model trained in Rome still work on roads of another country (Czech Republic)?

## 2. How to run the project

### Quick start: try the app

Open [`notebooks/demo.ipynb`](notebooks/demo.ipynb) in Google Colab (badge above) and run all the
cells: it downloads the repository, which already contains the trained weights (`weights/`) and
4 example images (`examples/`), and starts the app. No data download and no training needed.

To check the whole pipeline, step by step, use
[`notebooks/pipeline_test.ipynb`](notebooks/pipeline_test.ipynb) (Colab or Kaggle, about 10 minutes
on a GPU).

### Running the full pipeline

All the code runs on Google Colab (free T4 GPU). Training was done on Kaggle
(free T4 GPU, 30 h per week), because Colab stops long GPU sessions.

### Repository structure

```
road-damage-italy/
├── README.md
├── app.py                  the web application (Gradio)
├── requirements.txt        libraries to install
├── scripts/                the pipeline: data, training, evaluation, figures
├── notebooks/              demo.ipynb (the app) and pipeline_test.ipynb (step-by-step test)
├── weights/                trained models used by the app
├── examples/               example images for the app
└── figures/                figures of the README (made by scripts/make_figures.py)
```

All the commands are run from the main folder of the repository
(e.g. `python scripts/train.py ...`): the scripts read and write `data/` and `runs/`
there. These two folders are not on GitHub (too big): they are created by the scripts.

### The pipeline

The project is a pipeline of small scripts. Each script does one step and saves
its result in a folder that the next step reads:

| Step | Script | What it does | Result |
|---|---|---|---|
| 1 | `scripts/download_data.py` | downloads the Rome dataset from Zenodo and unzips it | `data/raw/` |
| 2 | `scripts/prepare_data.py` | converts the labels to YOLO format and splits the images into train / val / test by groups | `data/yolo/` |
| 3a | `scripts/download_rdd_czech.py` | downloads RDD2022 from FigShare and keeps only the Czech images | `data/rdd_czech/` |
| 3b | `scripts/prepare_rdd_czech.py` | converts the Czech images (XML labels) to YOLO format, as an out-of-domain test set | `data/rdd_czech_yolo/` |
| 4 | `scripts/train.py` | fine-tunes YOLO11n on the Rome train set (7 experiments, one at a time) | `runs/<experiment>/weights/best.pt` |
| 5 | `scripts/evaluate.py` | measures every trained model on the Rome test set and on the Czech test set | `test_results.csv` |
| 6 | `scripts/evaluate_zeroshot.py` | zero-shot baseline: YOLO-World with text prompts, no training on our data | printed on screen |
| 7 | `scripts/benchmark.py` | measures size (parameters, GFLOPs, MB) and speed (ms per image) on CPU and GPU | `benchmark.csv` |
| 8 | `scripts/make_figures.py` | makes the analysis figures (classical methods, predictions on Rome and Czech) | `figures/*.png` |
| 9 | `app.py` | Gradio web app: upload a road image or a short video, get the detected damage | public link |

### Step 1: download the data

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

The script asks the Zenodo API which files the dataset record contains,
downloads them (`archive.zip`, 193.5 MB) and unzips them into `data/raw/`.
If the file is already there **with the right size**, the download is skipped;
a half-downloaded file has the wrong size, so it is downloaded again.

### Step 2: prepare the data for YOLO

```bash
python scripts/prepare_data.py
```

The script reads every label file, converts the boxes to YOLO format, splits the
images into train / val / test **by groups** (see [Dataset](#3-dataset)) and writes:

```
data/yolo/
├── images/train/  images/val/  images/test/    (.jpg)
├── labels/train/  labels/val/  labels/test/    (.txt, one line per box: class cx cy w h)
└── data.yaml                                   (folders + class names, read by YOLO)
```

Example of the conversion of one box:

```
original label:  0  0.582812 0.500000  0.626563 0.500000  0.626563 0.613889  0.582812 0.613889
                 class  x1 y1  x2 y2  x3 y3  x4 y4        (4 corners, normalized 0-1)
YOLO label:      0  0.604688 0.556944 0.043751 0.113889
                 class  cx cy  w h                         (center and size, normalized 0-1)
```

The random seed is fixed (42), so the split is the same every time the script is run.

### Step 3: prepare the Czech test set

To test the model on roads of **another country** (domain shift), we use the
Czech Republic images of RDD2022 (Arya et al., 2024), available on
[FigShare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547).
RDD2022 is a single 13.26 GB zip with one zip per country inside.
`scripts/download_rdd_czech.py` downloads it, takes out only `Czech.zip`,
deletes the big file and unzips the Czech data into `data/rdd_czech/`
(if `data/Czech.zip` is already there, the download is skipped).
Before downloading 13 GB the script asks for confirmation; `--yes` skips the
question (used in the notebook, where a checkbox gives the permission instead).

```bash
python scripts/download_rdd_czech.py        # asks "Continue? (y/n)"
python scripts/prepare_rdd_czech.py
```

RDD labels are Pascal VOC XML files with box corners in **pixels**. The script
divides them by the image size (read from the image itself) and maps the RDD classes
to ours:

| RDD class | Meaning | Our class |
|---|---|---|
| D00 | longitudinal crack | 1 crack |
| D10 | transverse crack | 1 crack |
| D20 | alligator crack | 1 crack |
| D40 | pothole | 0 pothole |
| — | (no manholes in RDD) | — |

Only the RDD "train" folder has public labels: all its 2829 images are used as a
**test set** (the model never trains on them). Result: 197 potholes, 1548 cracks,
1757 images without damage. Since RDD has no manholes, the Czech results use only
the 2 shared classes (pothole, crack).

### Step 4: training

```bash
python scripts/train.py yolo11n_640 runs           # <experiment name> <output folder>
python scripts/train.py yolo11n_640 runs_test 3    # quick test: only 3 epochs (1-2 minutes on a GPU)
```

`train.py` has one dictionary `BASE` with the settings shared by all the experiments
(100 epochs maximum, early stopping after 20 epochs without improvement, 640 px images,
batch 16, seed 0) and one dictionary per experiment with **only what it changes**:

| Experiment | What changes with respect to `yolo11n_640` | Question it answers |
|---|---|---|
| `yolo11n_640` | nothing (COCO weights, all layers trained, default augmentation) | reference model |
| `yolo11n_1280` | 1280 px images, batch 8 | does a higher resolution help with small damage? |
| `yolo11n_scratch` | random weights (`yolo11n.yaml` instead of `yolo11n.pt`) | how much does COCO pretraining help? |
| `yolo11n_frozen` | backbone frozen (layers 0-10), only neck and head trained | is it enough to retrain the last layers? |
| `yolo11n_noaug` | no data augmentation | how much does augmentation help? |
| `yolo11n_lightaug` | weaker augmentation, no mosaic | |
| `yolo11n_strongaug` | stronger augmentation (brightness, rotation, zoom, mixup) | does more variety help on another country? |

Changing **one thing at a time** means that every difference in the results can be
explained by that one change.

Note: with a *relative* output folder (e.g. `runs`), Ultralytics 8.4 saves the results in
`runs/detect/<output folder>/<experiment>/`; with an absolute one (e.g. `/kaggle/working/runs`,
as used for the real trainings) exactly in `<output folder>/<experiment>/`.

The experiments were trained on **Kaggle** (free T4 GPU, 15-30 minutes each), because
Colab stops long GPU sessions. Each run saves in `runs/<experiment>/`:
`weights/best.pt` (the epoch with the best validation mAP), `results.csv` and
`results.png` (metrics and losses at every epoch) and `args.yaml` (all the settings used).

### Step 5: evaluation

```bash
python scripts/evaluate.py runs                  # all the models
python scripts/evaluate.py runs yolo11n_640      # one model only
```

Each model (`best.pt`, the epoch with the best **validation** mAP) is evaluated on the
**test** images of both test sets, with the same image size used in training. The test
images were never used for training nor for choosing the epoch, so these numbers are an
honest estimate on new roads. The script reports, for every model and test set:

- **AP50 of each class**: the area under the precision-recall curve of that class, where a
  prediction counts as correct if its box overlaps a true box with IoU ≥ 0.5;
- **mAP50**: the mean of the AP50 of the classes;
- **mAP50-95**: the same, averaged over 10 IoU thresholds from 0.50 to 0.95 (stricter: it
  also rewards precise boxes);
- **mAP50 (pothole+crack)**: the mean over the 2 classes that exist in both test sets,
  for a fair comparison between Rome and Czech.

### Step 6: zero-shot baseline

```bash
python scripts/evaluate_zeroshot.py
```

Do we really need to train a network? **YOLO-World** (`yolov8s-worldv2.pt`) is an
open-vocabulary detector: it was pretrained on large image-text datasets and finds objects
described with **words**, through a CLIP text encoder. We give it our 3 classes as text
prompts and use it **without any training on our data**.

To be fair to YOLO-World, we try 3 prompt sets, choose the best one on the
**validation** split, and use the test split only once:

| Prompt set | pothole | crack | manhole |
|---|---|---|---|
| simple | "pothole" | "crack" | "manhole" |
| descriptive | "pothole in the road" | "crack in the asphalt" | "manhole cover" |
| synonyms | "hole in the road" | "road crack" | "sewer cover" |

The best set on validation is **descriptive**.

### Step 7: speed and size

```bash
python scripts/benchmark.py runs
```

For YOLO11n 640, YOLO11n 1280 and YOLO-World, the script measures the **size** (parameters,
GFLOPs = billions of operations per image, weights file in MB) and the **time per image**,
one image at a time like in the app, on the CPU and (if available) on the GPU. The time is
split into the 3 steps of the pipeline: pre-processing, network, post-processing (NMS).
50 test images are timed, after 5 warm-up images that are not counted.

### Step 8: figures

```bash
python scripts/make_figures.py runs/yolo11n_640/weights/best.pt 640
```

Makes the 3 figures in `figures/`: classical image processing on 3 Rome test images, and true
boxes (green) vs predictions (red) on 6 random test images of Rome and of the Czech Republic.

### Step 9: the app

```bash
python app.py
```

Starts the Gradio web app and prints a public link (see [The application](#7-the-application)).
It needs the weights in `weights/` and the example images in `examples/`.

## 3. Dataset

**Source.** *Road Damage Dataset: Potholes, Cracks and Manholes*
(Giordani et al., Scientific Reports, 2026), license CC BY 4.0,
[Zenodo](https://doi.org/10.5281/zenodo.17834373).

- 2009 images (640×360) from Rome and nearby towns (e.g. Sacrofano)
- 1907 video frames from a GoPro HERO7 mounted on a moving vehicle
- 102 photos from a Samsung Galaxy A14 (static captures)
- 3 classes: `0 pothole` (1261), `1 crack` (2519), `2 manhole` (957)

**Label conversion.** Each label gives the 4 corners of the box
(8 normalized numbers). Boxes are axis-aligned, so `prepare_data.py`
converts them to YOLO format (center x, center y, width, height)
using the min/max of the corners.

**Train/val/test split without data leakage.** Consecutive frames of a
video look almost identical. With a random split, the same pothole could
appear in both train and test, and the test mAP would be inflated.
We therefore split by *groups* of images taken close in time, and each
group goes entirely into one split:

| Image type | Example name | Group |
|---|---|---|
| GoPro frame with timestamp | `vlcsnap-2025-02-19-14h00m39s870` | 5-minute window (vehicle moving → different road) |
| GoPro numbered frame | `vlcsnap-00081` | block of 20 consecutive numbers |
| Phone photo | `20250216_164325` | whole day (taken on foot, same damage may be photographed more than once) |

**How the split works.**
1. Every image gets a group from its file name (table above): 60 groups in total.
2. The groups are shuffled with a fixed seed (42), so the split is the same every time.
3. The shuffled groups fill train until 70% of the images, then val until 85%,
   then test. **A group is never split**: if it crosses the 70% limit,
   it goes entirely into train. This is why the final split is ~72 / 14 / 15%.

Example with 100 images:

| Group (after shuffling) | Images | Already assigned | Goes to |
|---|---|---|---|
| A | 30 | 0 | train |
| B | 25 | 30 | train |
| C | 20 | 55 (< 70) | train (whole group, even if it ends at 75) |
| D | 10 | 75 (≥ 70, < 85) | val |
| E | 15 | 85 (≥ 85) | test |

> **Why this step is essential for reliable results.** Without groups, two frames
> taken one second apart (same road, same pothole) could end up one in train and
> one in test. The model would then be tested on images it has practically
> already seen, and the test mAP would measure *memory*, not the ability to
> detect damage on new roads. With the group split, every test image comes from
> a stretch of road that the model **never saw** during training.
>
> Note: the dataset paper uses a **random** split, so its numbers are not directly
> comparable with ours: our test is harder, but more honest.

| Split | Images | Pothole | Crack | Manhole |
|---|---|---|---|---|
| train | 1440 | 858 | 1740 | 706 |
| val | 277 | 195 | 328 | 140 |
| test | 292 | 208 | 451 | 111 |

## 4. The neural network

*(TODO)*

## 5. Experiments

*(TODO)*

## 6. Results

### Rome test set (292 images, roads never seen in training)

| Model | Pothole AP50 | Crack AP50 | Manhole AP50 | **mAP50** | mAP50-95 |
|---|---|---|---|---|---|
| YOLO11n 640 (reference) | 0.222 | 0.212 | 0.616 | 0.350 | 0.154 |
| YOLO11n 1280 | 0.264 | 0.224 | 0.644 | **0.377** | **0.163** |
| frozen backbone | 0.279 | 0.207 | 0.536 | 0.341 | 0.158 |
| from scratch (no COCO) | 0.167 | 0.085 | 0.390 | 0.214 | 0.097 |
| no augmentation | 0.163 | 0.062 | 0.386 | 0.204 | 0.086 |
| light augmentation | 0.254 | 0.077 | 0.520 | 0.284 | 0.130 |
| strong augmentation | 0.146 | 0.128 | 0.508 | 0.261 | 0.116 |

| YOLO-World zero-shot (no training) | 0.003 | 0.000 | 0.153 | 0.052 | 0.017 |

### Rome → Czech Republic (domain shift)

mAP50 over the 2 shared classes (pothole, crack):

| Model | Rome | Czech | Drop |
|---|---|---|---|
| YOLO11n 640 | 0.217 | 0.045 | −79% |
| YOLO11n 1280 | 0.244 | 0.029 | −88% |
| frozen backbone | 0.243 | 0.022 | −91% |
| from scratch | 0.126 | 0.013 | −90% |
| no augmentation | 0.113 | 0.019 | −83% |
| light augmentation | 0.165 | 0.014 | −92% |
| **strong augmentation** | 0.137 | **0.055** | **−60%** |

**Why does a model trained in Rome work so much worse in the Czech Republic?** "A road is a
road" for a person, but not for a network: it learns the statistical regularities of its
training images, and when new images are systematically different, it makes more mistakes
(**domain shift**). Looking at the predictions image by image
([`figures/czech_predictions.png`](figures/czech_predictions.png)) shows two different causes.

1. **The images are really different.** All the Rome images come from the same GoPro, at the
   same height and angle, with the orange car hood at the bottom, in the light of Rome in
   February, on Italian asphalt with Italian road markings. The network learned to rely on
   these details too. The Czech images come from another camera (square 600×600 images, no
   hood), another angle, another asphalt and other markings: for example, a road arrow is
   detected as damage, because the model never saw that kind of arrow in Rome.
2. **The labels are drawn differently.** In the Rome dataset a crack is labelled as a damaged
   **area** (one box around the whole broken zone). In RDD2022 every crack is a **line**
   (longitudinal, transverse...) with its own thin box. In image `Czech_003364` the model finds
   the damaged zone and draws one large box, as it learned in Rome, while RDD has three small
   boxes inside it: the large box overlaps each small one with IoU < 0.5, so the metric counts
   one false alarm and three missed cracks. On the other hand, thin isolated cracks, carefully
   labelled in RDD, are often ignored, because in Rome a single thin crack was usually not
   labelled on its own.

So part of the ~80% drop is a real failure of the model (cause 1) and part is a difference in
the labelling rules that the metric cannot see (cause 2); the numbers alone cannot separate
them. A clue for cause 1: the model trained with **strong augmentation**, which saw more varied
images (brightness, rotation, zoom), loses the least (−60% instead of −79%): more variety during
training means less dependence on the details of Rome. It is worse on Rome, though, so there is
a trade-off between in-domain accuracy and robustness.

![True boxes (green) vs predictions (red) on Czech images](figures/czech_predictions.png)

### Speed and size (one image at a time, Kaggle: CPU and Tesla T4 GPU)

| Model | Parameters | GFLOPs | Weights | CPU | GPU (T4) |
|---|---|---|---|---|---|
| **YOLO11n 640** | 2.6 M | 6.6 | 5.5 MB | **52 ms (19 images/s)** | 9 ms (115 images/s) |
| YOLO11n 1280 | 2.6 M | 27.0 | 5.6 MB | 144 ms (7 images/s) | 15 ms (69 images/s) |
| YOLO-World s | 12.8 M | 32.1 | 25.9 MB | 137 ms (7 images/s) | 12 ms (81 images/s) |

Times depend on the machine: on the (slower) Google Colab CPU, YOLO11n 640 took 81 ms per image.

*(TODO: discussion of the results)*

## 7. The application

The app (`app.py`) is a [Gradio](https://www.gradio.app/) web page that runs on Google Colab
and gives a public link that works from any browser.

**What the user does:** uploads a road image (or clicks one of 4 examples from the Rome test
set), chooses the model (640 fast / 1280 more accurate) and the confidence threshold, and
clicks *Detect damage*.

**What the user gets:** the image with the boxes, the number of detections per class, and the
time of each step of the pipeline on the CPU or GPU.

**From the image to the tensor and back** (everything happens inside `model.predict()`):

| Step | What happens | Data |
|---|---|---|
| 1. input | Gradio gives the uploaded image as a PIL image | RGB, e.g. 640×360 pixels, values 0-255 |
| 2. pre-processing | resize (letterbox: the longest side becomes 640 or 1280, grey padding keeps the proportions), channels first, values divided by 255 | tensor `[1, 3, H, W]`, float, values 0-1 |
| 3. network | YOLO11n forward pass (CPU or GPU) | thousands of candidate boxes, each with 4 coordinates + 3 class scores |
| 4. post-processing | keep the boxes above the confidence threshold, **NMS** removes duplicate boxes of the same object, coordinates back to the original image size | list of boxes: corners in pixels, class, confidence |
| 5. output | `result.plot()` draws the boxes (BGR image, reversed to RGB for the browser); the classes are counted for the table; `result.speed` gives the time of steps 2-4 | image + table + text |

**Video tab.** The user can also upload a short video filmed from a car (the first 30 s are
analysed). Every frame goes through `model.track()` = the same detection pipeline +
**tracking** (ByteTrack): each box is linked to the boxes of the previous frames and gets an ID
that stays the same while the damage is visible. The app counts the **different IDs** of each
class, so every damage is counted **once**, not once per frame ("3 potholes, 8 cracks in this
stretch of road": what a city would need for road maintenance). The annotated frames are written
with OpenCV and converted with `ffmpeg` to H.264, the video format that browsers can play.

**How the code talks to the network:** the two models are loaded **once** when the app starts
(`YOLO("weights/yolo11n_640.pt")`), not at every click. The function `detect(image, model_name,
conf)` is connected to the button: Gradio calls it with the inputs and shows the 3 values it
returns in the 3 output components.

## 8. Screenshots

*(TODO)*

## 9. References

- E. Giordani et al., Road Damage Dataset: Potholes, Cracks and Manholes,
  *Scientific Reports* 16:15318 (2026). Data: https://doi.org/10.5281/zenodo.17834373
- D. Arya et al., RDD2022: A multi-national image dataset for automatic road damage
  detection, *Geoscience Data Journal* 11(4):846-862 (2024),
  https://doi.org/10.1002/gdj3.260. Data: [FigShare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
- *(TODO: YOLO11, COCO, YOLO-World)*
