# Road Damage Detection on Italian Roads

Detecting **potholes, cracks and manholes** in images from a low-cost dashboard camera,
with a YOLO11n network fine-tuned on a dataset collected in Rome.

Course project, CSCI 4052U Machine Learning II, Ontario Tech University (Fall 2026).

- **Run the app on Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fmframar/road-damage-italy/blob/main/notebooks/demo.ipynb) — run all the cells, then open the public `.gradio.live` link

---

## 1. The problem

Road damage is a real problem in many Italian cities, and Rome is the best-known case: in
2020-2021 the city's reporting system collected about **11,000 reports of damaged road surface**
([ACOS, Roma Capitale](https://www.agenzia.roma.it/documenti/schede/sinistri_e_risarcimenti_danni_da_mancata_manutenzione_stradale_def.pdf)),
and every year 300 to 600 road works are opened only to repair the asphalt
([Avvenire, 2026](https://www.avvenire.it/economia/motori/roma-migliora-ma-resta-la-capitale-delle-buche_103734)).
Yet potholes are still found by **people**: in Oshawa (Ontario), where this project was
developed, residents report them online
([Service Oshawa](https://oshawa.ca/en/transportation-parking/road-maintenance.aspx)) or by
phone, and cities must patrol their roads to meet the provincial *Minimum Maintenance Standards*.

**Goal.** A camera on a vehicle that drives around the city every day (a bus, a garbage truck)
could do this **automatically**: given a road image, find every **pothole**, **crack** and
**manhole** and draw a box around it (object detection). Manholes are not damage, but they are
included on purpose: a dark round shape on the asphalt is exactly what could be confused with a
pothole. In a video, each damage must be counted once (tracking), to answer the question a city
really has: *how many potholes are there in this street?*

**Why classical image processing is not enough.** A pothole is darker than the asphalt and a
crack is a thin edge, so the obvious classical approach is to look for dark pixels
(thresholding) or for edges (Canny). On real images (figure below) shadows are darker than any
pothole, cars, trees and road markings give more edges than the damage, a manhole gives the same
response as a pothole, and a thin crack can give no response at all. These methods react to
**contrast**, not to **what the object is**, and with changing light, asphalt and cameras no
fixed threshold works. *(Green boxes: the true damage.)*

![Classical image processing: thresholding and Canny edges on three Rome test images](figures/classical_baseline.png)

**The neural network approach.** A convolutional neural network is not given rules written by
hand: it **learns** what a pothole, a crack and a manhole look like from thousands of labelled
examples, including their context (a shadow has the shape of the object that casts it, a manhole
is round and regular, a pothole has broken edges). We fine-tune **YOLO11n**, a small and fast
detector pretrained on COCO, on images of Italian roads, and ask four questions:

1. Is fine-tuning needed, or can a general model that understands text (YOLO-World) do it alone?
2. How much do COCO pretraining, image resolution and data augmentation help?
3. Is the model fast enough for a vehicle without a GPU?
4. Does a model trained in Rome still work on the roads of another country (Czech Republic)?

## 2. How to run the project

**Try the app (2 minutes):** open [`notebooks/demo.ipynb`](notebooks/demo.ipynb) in Google Colab
(badge above) and run all the cells. The repository already contains the trained weights and
4 example images: no data download and no training needed. A GPU is optional.

**Check the whole pipeline:** [`notebooks/pipeline_test.ipynb`](notebooks/pipeline_test.ipynb)
runs every step below on Colab or Kaggle and checks its result (about 10 minutes on a GPU).

```
road-damage-italy/
├── app.py            the web application (Gradio)
├── scripts/          the pipeline: data, training, evaluation, figures (details: scripts/README.md)
├── notebooks/        demo.ipynb (the app) and pipeline_test.ipynb (step-by-step test)
├── weights/          the two trained models used by the app
├── examples/         example images for the app
└── figures/          figures of this README
```

The project is a pipeline of small scripts, run from the main folder. Each one does one step
and saves its result for the next one (each step is explained in [`scripts/README.md`](scripts/README.md)):

| Step | Command | What it does |
|---|---|---|
| 1 | `python scripts/download_data.py` | downloads the Rome dataset from Zenodo |
| 2 | `python scripts/prepare_data.py` | converts the labels to YOLO format, splits train / val / test by groups |
| 3 | `python scripts/download_rdd_czech.py`<br>`python scripts/prepare_rdd_czech.py` | downloads and converts the Czech test set (RDD2022) |
| 4 | `python scripts/train.py <experiment> runs` | fine-tunes YOLO11n (7 experiments) |
| 5 | `python scripts/evaluate.py runs` | measures every model on the Rome and Czech test sets |
| 6 | `python scripts/evaluate_zeroshot.py` | zero-shot baseline with YOLO-World |
| 7 | `python scripts/benchmark.py runs` | size and speed on CPU and GPU |
| 8 | `python scripts/make_figures.py <weights>` | the figures of this README |
| 9 | `python app.py` | starts the web app |

## 3. Dataset

**Rome (training and test).** *Road Damage Dataset: Potholes, Cracks and Manholes*
(Giordani et al., *Scientific Reports*, 2026, CC BY 4.0, [Zenodo](https://doi.org/10.5281/zenodo.17834373)):
2009 images (640×360) of Rome and nearby towns, 1907 of them are frames of a GoPro mounted on a
moving car and 102 are phone photos. 3 classes: pothole (1261 boxes), crack (2519), manhole (957).
The labels give the 4 corners of each box, converted to the YOLO format (center, width, height).

**A split without data leakage.** Consecutive video frames are almost identical: with a random
split, a frame could be in train and the frame one second later in test, and the model would be
tested on a road it has practically already seen. The test mAP would then measure *memory*, not
the ability to find damage on new roads. So we split by **groups** of images taken close in
time, read from the file name, and a group always goes entirely into one split:

| Image type | Example name | Group |
|---|---|---|
| GoPro frame with time | `vlcsnap-2025-02-19-14h00m39s870` | 5-minute window (the car has moved to another road) |
| GoPro numbered frame | `vlcsnap-00081` | block of 20 consecutive numbers |
| Phone photo | `20250216_164325` | whole day (the same damage may be photographed twice) |

The 60 groups are shuffled with a fixed seed and assigned to train (~70%), val (~15%) and test
(~15%). Every test image comes from a stretch of road the model **never saw** in training.
For reference, the dataset paper reports mAP50 0.454 on validation for YOLO11n, with a random
split at image level and tuned hyperparameters: our protocol is stricter, so the numbers are not
directly comparable.

| Split | Images | Pothole | Crack | Manhole |
|---|---|---|---|---|
| train | 1440 | 858 | 1740 | 706 |
| val | 277 | 195 | 328 | 140 |
| test | 292 | 208 | 451 | 111 |

**Czech Republic (test only).** To test the model on roads of another country we use the 2829
Czech images of RDD2022 (Arya et al., 2024): another camera, other roads, other annotators.
Their crack types (D00, D10, D20) become *crack* and D40 becomes *pothole*; RDD has no
manholes, so the Czech results use only these 2 classes. The model never trains on them.

## 4. The neural network

### What the network must produce

The task is **object detection**: for an input image, a list of boxes, each with 4 coordinates,
a class (pothole, crack, manhole) and a confidence between 0 and 1. YOLO ("You Only Look Once",
Redmon et al., 2016) does this with **a single forward pass** of a convolutional network over the
whole image, which makes it fast enough for real time. We use **YOLO11n** (Ultralytics, 2024),
the smallest model of the YOLO11 family: 2.6 M parameters and 6.6 GFLOPs per 640×640 image.

### Architecture

```mermaid
flowchart LR
    A["image<br>640×640×3"] --> B["Backbone<br>Conv + C3k2 blocks<br>stride 2 → 320, 160, 80, 40, 20<br>+ SPPF + C2PSA (attention)"]
    B -- "80×80, 40×40, 20×20<br>feature maps" --> C["Neck<br>upsample + concatenate<br>(multi-scale fusion)"]
    C -- "80×80 · 40×40 · 20×20" --> D["Head (Detect)<br>per cell: box + 3 class scores<br>8400 candidates"]
    D --> E["confidence threshold<br>+ NMS"] --> F["final boxes"]
```

The network is built from the elements of a convolutional neural network:

- **Backbone (layers 0-10): feature extraction.** Each `Conv` block is a 3×3 **convolution**
  (learned filters that slide over the image) + **batch normalization** + **SiLU activation**
  (a smooth version of ReLU: `x · sigmoid(x)`, almost equal to ReLU for positive values, but it
  lets small negative values through instead of cutting them to 0). Several convolutions have
  **stride 2** and halve width and height, so a 640×640 image becomes feature maps of 80×80,
  40×40 and 20×20 cells: smaller but deeper (up to 256 channels), and each cell "sees" a larger
  part of the image. The first layers learn edges and colours, the deeper ones textures (broken
  asphalt) and shapes (a round cover). Three kinds of blocks are repeated:
  - `C3k2`: a group of convolutions where part of the input **skips** the convolutions and is
    joined again at the end (a shortcut, the same idea as in ResNet): the information and the
    gradient flow more easily, with fewer computations (Ultralytics' version of a *CSP* block);
  - `SPPF`: **max pooling** applied three times in a row, with the results put together: each
    cell gets information about regions of different sizes around it (a pothole can be small or large);
  - `C2PSA`: a **self-attention** block (the idea of Transformers): every position of the map can
    look at all the others, so distant parts of the image are related (a shadow and the car that
    casts it). It is expensive, so it is used only on the smallest map (20×20).
- **Neck (layers 11-22): multi-scale fusion.** The neck is the middle part, between the backbone
  and the head. The deep 20×20 map knows *what* is in the image but has lost the details: a thin
  crack or a far pothole almost disappears. The neck **upsamples** the small maps (every value is
  repeated to double width and height) and **concatenates** them (puts their channels side by
  side) with the earlier, more detailed maps. The result, called a *feature pyramid*, is three
  maps with both meaning and detail: 80×80 for small objects, 40×40 for medium ones, 20×20 for
  large ones.
- **Head (layer 23, `Detect`): prediction.** Every cell of the three maps proposes one box:
  the distances from the cell to the 4 sides of the box (anchor-free) and a score for each of
  the 3 classes. For a 640×640 image this gives 80² + 40² + 20² = **8400 candidates**. Boxes
  below the **confidence threshold** are dropped, and **non-maximum suppression (NMS)** keeps
  only the most confident box among those that overlap a lot (duplicates of the same object).

### Compared with the YOLO studied in the course

YOLO11n keeps the idea of the original YOLO (one network, one pass, a grid of predictions), but
adds the ideas of the later detectors seen in the course (SSD, YOLOv2, Feature Pyramid Networks):

| | YOLO (Redmon et al., 2016) | YOLO11n (used here) |
|---|---|---|
| Grid | one 7×7 grid, 2 boxes per cell: 98 boxes | three grids, 80×80, 40×40, 20×20: 8400 candidates |
| Small objects | coarse features, fails on groups of small objects | feature pyramid (top-down path + lateral joins, as in FPN) gives fine maps strong semantics |
| Head | 2 fully connected layers | fully convolutional, as in SSD and YOLOv2 |
| Boxes | regressed directly (anchors arrive with YOLOv2) | anchor-free: distances from the cell to the 4 sides of the box |
| Classes | one class distribution per cell | class scores for every candidate |
| Layers | 24 convolutions + 2 FC, leaky ReLU | convolutions with batch norm (from YOLOv2) and SiLU, shortcut blocks (C3k2), attention (C2PSA) |
| Loss | sum-squared error, weights λcoord / λnoobj, √w and √h for small boxes | a box loss based on IoU (overlap) + classification loss + DFL |
| Pretraining | ImageNet classification, backbone only | COCO detection, the whole detector |

Three lessons of the course show up in our own experiments. **Input resolution** is the main
accuracy/speed knob (SSD300 → SSD512 in the lecture; here 640 → 1280 px: +8% mAP50, 2.8× slower
on a CPU). **Augmentation** is not a detail (the largest single gain in the SSD ablation; here
mAP50 goes from 0.204 without augmentation to 0.350). And the **network forward pass dominates**
the time (about 80% of SSD's; here 50 of the 52 ms per image on a CPU, while pre-processing and
post-processing with NMS together take less than 2 ms).

### Training: loss and optimization

During training the predicted boxes are matched with the true boxes and three **losses** are
minimized together (they are the curves in `results.png`): **box loss** (how much the box
is shifted or of the wrong size), **classification loss** (binary cross-entropy: wrong class)
and **DFL loss** (precision of the box sides). The optimizer (AdamW, chosen
automatically by Ultralytics) updates the 2.6 M weights by **gradient descent**, one batch of 16
images at a time. Two tools fight **overfitting** on our small dataset: **data augmentation**
(random changes of colour, position, scale and mosaics of 4 images at every epoch) and
**early stopping** (training stops when the validation mAP has not improved for 20 epochs, and
we keep the best epoch).

### Pretrained weights and fine-tuning

Training 2.6 M weights from random values needs far more than our 1440 images. We start from
the official `yolo11n.pt` weights, trained by Ultralytics on **COCO** (Lin et al., 2014):
about 118,000 images with 80 classes of everyday objects (people, cars, bicycles, animals...).
COCO has no potholes, but what the first layers learned (edges, textures, shapes, the
difference between a shadow and an object) is useful for asphalt too: this is **transfer
learning**.

**Fine-tuning.** The COCO head predicts 80 classes, ours 3. Ultralytics rebuilds the last part
of the head for 3 classes and copies all the other weights from COCO (the training log says
*"Transferred 493/499 items from pretrained weights"*: only the 6 class-dependent tensors start
from random values). Then **all the layers** are trained on the Rome images, so the pretrained
weights slowly adapt to the new task. The experiments compare this with the two extremes:
training the same network **from scratch** (random weights), and keeping the pretrained
**backbone frozen** while training only neck and head.

## 5. Experiments

All the experiments fine-tune YOLO11n on the Rome train split, on Kaggle (T4 GPU), with the
same settings: at most 100 epochs, early stopping after 20 epochs without improvement on the
validation split, `best.pt` = the epoch with the best validation mAP. Each experiment changes
**one thing** with respect to the reference model, so every difference in the results can be
explained by that change:

| Experiment | What changes | Question |
|---|---|---|
| **YOLO11n 640** | nothing: COCO weights, all layers trained, default augmentation | reference model |
| YOLO11n 1280 | input images of 1280 px instead of 640 | does a higher resolution help with small damage? |
| from scratch | random weights instead of COCO | how much does pretraining help? |
| frozen backbone | backbone (layers 0-10) not trained, only neck and head | is it enough to retrain the last layers? |
| no / light / strong augmentation | less or more random changes to the training images | how much does augmentation help, and does it help on another country? |

**Zero-shot baseline.** Do we need to train at all? **YOLO-World** (Cheng et al., 2024) is an
open-vocabulary detector: thanks to a CLIP text encoder it finds objects described with
**words**. We use it **without any training on our data**, with the 3 classes written as text
prompts. To be fair, we try 3 sets of prompts, choose the best on the validation split
("pothole in the road", "crack in the asphalt", "manhole cover") and use the test split once.

## 6. Results

**Metrics.** A predicted box is correct if it has the right class and overlaps a true box with
**IoU ≥ 0.5** (area of the intersection / area of the union). The **AP50** of a class is the area
under its precision-recall curve (precision: how many predictions are right; recall: how many
true damages are found). **mAP50** is the mean over the classes; **mAP50-95** repeats the
computation for IoU from 0.50 to 0.95 and is stricter (it also rewards precise boxes).

### Rome test set (292 images, roads never seen in training)

| Model | Pothole AP50 | Crack AP50 | Manhole AP50 | **mAP50** | mAP50-95 |
|---|---|---|---|---|---|
| *YOLO-World, zero-shot (baseline)* | *0.003* | *0.000* | *0.153* | *0.052* | *0.017* |
| YOLO11n 640 (reference) | 0.222 | 0.212 | 0.616 | 0.350 | 0.154 |
| YOLO11n 1280 | 0.264 | 0.224 | 0.644 | **0.377** | **0.163** |
| frozen backbone | 0.279 | 0.207 | 0.536 | 0.341 | 0.158 |
| from scratch (no COCO) | 0.167 | 0.085 | 0.390 | 0.214 | 0.097 |
| no augmentation | 0.163 | 0.062 | 0.386 | 0.204 | 0.086 |
| light augmentation | 0.254 | 0.077 | 0.520 | 0.284 | 0.130 |
| strong augmentation | 0.146 | 0.128 | 0.508 | 0.261 | 0.116 |

**What the results say.**

- **Fine-tuning is needed.** YOLO-World, used without training, reaches mAP50 0.052: 7 times
  less than our fine-tuned YOLO11n (0.350), with a model 5 times bigger. It finds only some
  manholes ("manhole cover" is a common object in web images) and almost never potholes and
  cracks: a general model does not know a specialised domain, labelled examples are needed.
- **COCO pretraining matters.** The same network trained from scratch loses 39% of mAP50
  (0.214 vs 0.350): 1440 images are not enough to learn everything from zero. Freezing the
  pretrained backbone costs almost nothing (0.341): the features learned on COCO (edges,
  textures, shapes) are already good for roads, only neck and head need to adapt.
- **Resolution helps small damage.** With 1280 px images small and far damage has 4 times more
  pixels, and the model reaches the best result (0.377, +8%), mainly on potholes and manholes;
  but it is 2.8 times slower on a CPU, so the app offers both models.
- **Augmentation: neither too little nor too much.** Without augmentation the network memorizes
  the training images (the validation loss rises after epoch 5: overfitting) and drops to 0.204;
  with strong augmentation the images become too hard to learn (underfitting, 0.261). The default
  augmentation is in the middle and is the best: an inverted U.
- **Easy and hard classes.** Manholes are found well (AP50 ≈ 0.62): round, regular, always similar.
  Potholes and cracks stay around 0.2: small, very different from each other, with unclear
  borders, and even the human boxes around a cracked area are partly subjective. The figure shows
  the typical errors: small far damage missed, dark patches taken for potholes, the same object
  with the wrong class, crack boxes of a different size than the label.

![True boxes (green) vs predictions (red) on Rome test images](figures/rome_predictions.png)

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

"A road is a road" for a person, but not for a network: it learns the regularities of its
training images, and when new images are systematically different it makes more mistakes
(**domain shift**). The predictions, looked at one by one, show two causes:

1. **Different images.** All the Rome images come from the same GoPro (same height and angle,
   orange car hood at the bottom), with Italian asphalt and road markings, and the network also
   learned to rely on these details. The Czech images come from another camera and angle, with
   other asphalt and markings: for example, a road arrow is detected as damage.
2. **Different labelling rules.** In Rome a crack is labelled as a damaged **area** (one box);
   in RDD2022 every crack is a **line** with its own thin box. In image `Czech_003364` the model
   draws one large box over the damaged zone, while RDD has three small boxes inside it: the
   overlap with each is below IoU 0.5, so the metric counts one false alarm and three missed cracks.

The numbers alone cannot separate the two causes. A clue for the first one: the model trained
with **strong augmentation** (more varied images) loses the least, −60% instead of −79%, but it is
worse on Rome: a trade-off between in-domain accuracy and robustness.

![True boxes (green) vs predictions (red) on Czech images](figures/czech_predictions.png)

### Speed and size (one image at a time, Kaggle CPU and Tesla T4 GPU)

| Model | Parameters | GFLOPs | Weights | CPU | GPU (T4) |
|---|---|---|---|---|---|
| **YOLO11n 640** | 2.6 M | 6.6 | 5.5 MB | **52 ms (19 images/s)** | 9 ms (115 images/s) |
| YOLO11n 1280 | 2.6 M | 27.0 | 5.6 MB | 144 ms (7 images/s) | 15 ms (69 images/s) |
| YOLO-World s | 12.8 M | 32.1 | 25.9 MB | 137 ms (7 images/s) | 12 ms (81 images/s) |

Times depend on the machine: on the slower Google Colab CPU, YOLO11n 640 took 81 ms per image.

## 7. The application

The app (`app.py`) is a [Gradio](https://www.gradio.app/) web page that runs on Google Colab
and gives a public link that works from any browser.

**Image tab.** The user uploads a road image (or clicks one of 4 examples from the Rome test
set), chooses the model (640 fast / 1280 more accurate) and the confidence threshold, and gets
the image with the boxes, the number of detections per class and the time of each step of the
pipeline.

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

The **Image** tab running on Google Colab with a T4 GPU, on an example image from the Rome test
set. The 1280 model finds a crack (confidence 0.45) and a pothole (0.27); the table counts the
detections per class, and the time is split into the three steps: 20 ms = 4 ms pre-processing +
14 ms network + 1 ms post-processing.

![The Image tab of the app: input image, detected damage, detections per class and inference time](figures/app_image_tab.png)

The **Video** tab works in the same way on a short video: with tracking, each damage keeps the same
ID from frame to frame and the table counts it only once (on the T4 GPU, a 238-frame video is
processed in about 15 s, 62 ms per frame including reading, drawing and writing the frames).

## 9. References

**The network (YOLO)**
- J. Redmon, S. Divvala, R. Girshick, A. Farhadi, *You Only Look Once: Unified, Real-Time Object
  Detection*, CVPR 2016: the original idea of YOLO (detection with a single forward pass).
- G. Jocher, J. Qiu, *Ultralytics YOLO11* (2024), https://docs.ultralytics.com/models/yolo11/:
  the version used here, with its pretrained weights.

**Data**
- E. Giordani et al., *Road Damage Dataset: Potholes, Cracks and Manholes*, Scientific Reports
  16:15318 (2026), https://doi.org/10.5281/zenodo.17834373 (training and test, Rome)
- D. Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection*,
  Geoscience Data Journal (2024), https://doi.org/10.1002/gdj3.260 (Czech test set)
- T.-Y. Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014 (pretraining data of YOLO11n)

**Zero-shot baseline**
- T. Cheng et al., *YOLO-World: Real-Time Open-Vocabulary Object Detection*, CVPR 2024
