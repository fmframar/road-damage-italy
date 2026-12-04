"""Step 8: make the analysis figures for the README and the slides.

  1. figures/classical_baseline.png
     Why classical image processing is unreliable: thresholding and Canny
     edges react to shadows, manholes and road markings, not only to damage.
  2. figures/rome_predictions.png
     True boxes (green) vs model predictions (red) on Rome test images.
  3. figures/czech_predictions.png
     Same, on Czech images: is the drop a real failure of the model,
     or do the two datasets simply draw the boxes differently?

Usage:   python scripts/make_figures.py <weights> [image size]
Example: python scripts/make_figures.py /content/drive/MyDrive/road-damage/runs_kaggle/yolo11n_640/weights/best.pt 640
Input:   data/yolo/ (step 2), data/rdd_czech_yolo/ (step 3), the weights of a trained model (step 4)
Result:  the 3 figures in figures/
"""
import os
import random
import sys

import cv2
import matplotlib
matplotlib.use("Agg")                      # save the figures to files, do not open windows
import matplotlib.pyplot as plt
from ultralytics import YOLO

if len(sys.argv) > 1:
    WEIGHTS = sys.argv[1]
else:
    WEIGHTS = "weights/yolo11n_640.pt"
if len(sys.argv) > 2:
    IMGSZ = int(sys.argv[2])
else:
    IMGSZ = 640

OUT = "figures"                            # folder of the figures shown in the README
NAMES = ["pothole", "crack", "manhole"]
GREEN = (0, 200, 0)                        # true boxes (RGB)
RED = (255, 0, 0)                          # predicted boxes (RGB)

# Images for figure 1, chosen by hand from the Rome test set (dashboard camera):
# a strong building shadow, road markings + manholes, a manhole-like cover.
CLASSICAL_IMAGES = [
    "vlcsnap-2025-02-18-18h31m02s378.jpg",
    "vlcsnap-2025-02-18-18h32m11s526.jpg",
    "vlcsnap-2025-02-18-18h33m11s843.jpg",
]


# ---------- Part 1: small helper functions ----------
def load_rgb(path):
    """Read an image file as RGB (OpenCV reads the colours in the order BGR)."""
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def label_path_of(img_dir, file_name):
    """data/.../images/test/x.jpg -> data/.../labels/test/x.txt"""
    name = os.path.splitext(file_name)[0] + ".txt"
    return img_dir.replace("images", "labels") + "/" + name


def read_labels(label_path, w, h):
    """YOLO label file -> list of boxes (class, x1, y1, x2, y2) in pixels."""
    boxes = []
    with open(label_path) as f:
        for line in f:
            if line.strip() == "":
                continue
            cls, cx, cy, bw, bh = line.split()
            cx = float(cx) * w               # normalized (0-1) -> pixels
            cy = float(cy) * h
            bw = float(bw) * w
            bh = float(bh) * h
            # center + size -> top-left corner (x1, y1) and bottom-right corner (x2, y2)
            boxes.append((int(cls), int(cx - bw / 2), int(cy - bh / 2),
                          int(cx + bw / 2), int(cy + bh / 2)))
    return boxes


def draw(img, boxes, color):
    """Draw boxes on an RGB image. A box is (class, x1, y1, x2, y2),
    or (class, x1, y1, x2, y2, confidence) for a prediction."""
    for box in boxes:
        cls, x1, y1, x2, y2 = box[:5]
        if len(box) == 6:                    # prediction: write the confidence too
            text = NAMES[cls] + f" {box[5]:.2f}"
        else:
            text = NAMES[cls]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, text, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


# ---------- Part 2: figure 1, classical image processing ----------
def classical_figure():
    img_dir = "data/yolo/images/test"
    # squeeze=False: "axes" is always a grid of rows and columns
    fig, axes = plt.subplots(len(CLASSICAL_IMAGES), 3, figsize=(18, 4 * len(CLASSICAL_IMAGES)),
                             squeeze=False)
    for row, file in zip(axes, CLASSICAL_IMAGES):
        rgb = load_rgb(img_dir + "/" + file)
        h, w = rgb.shape[:2]
        true_boxes = read_labels(label_path_of(img_dir, file), w, h)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Thresholding: keep the dark pixels (Otsu's method chooses the threshold)
        _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Canny: keep the strong edges (after a small blur that removes noise)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

        panels = [rgb.copy(),
                  cv2.cvtColor(dark, cv2.COLOR_GRAY2RGB),
                  cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)]
        titles = ["Image + true boxes", "Thresholding (dark pixels)", "Canny edges"]
        for ax, panel, title in zip(row, panels, titles):
            draw(panel, true_boxes, GREEN)   # the true boxes on every panel
            ax.imshow(panel)
            ax.set_title(title)
            ax.axis("off")

    fig.suptitle("Classical image processing: shadows, manholes and markings "
                 "give the same response as damage", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT + "/classical_baseline.png", dpi=110)
    plt.close(fig)
    print("Saved", OUT + "/classical_baseline.png")


# ---------- Part 3: figures 2 and 3, true boxes vs predictions ----------
def prediction_figure(model, img_dir, out_name, title):
    # only the images that contain at least one true box (label file not empty)
    files = []
    for file in sorted(os.listdir(img_dir)):
        if os.path.getsize(label_path_of(img_dir, file)) > 0:
            files.append(file)
    random.seed(0)                           # the same 6 images every time
    chosen = random.sample(files, 6)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, file in zip(axes.flat, chosen):  # axes.flat = the 6 panels one after the other
        path = img_dir + "/" + file
        rgb = load_rgb(path)
        h, w = rgb.shape[:2]
        true_boxes = read_labels(label_path_of(img_dir, file), w, h)

        result = model.predict(path, conf=0.25, imgsz=IMGSZ, verbose=False)[0]
        pred_boxes = []
        for xyxy, cls, conf in zip(result.boxes.xyxy.tolist(),   # corners in pixels
                                   result.boxes.cls.tolist(),    # class number
                                   result.boxes.conf.tolist()):  # confidence 0-1
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            pred_boxes.append((int(cls), x1, y1, x2, y2, conf))

        draw(rgb, true_boxes, GREEN)
        draw(rgb, pred_boxes, RED)
        ax.imshow(rgb)
        ax.set_title(f"{file}  (true: {len(true_boxes)}, predicted: {len(pred_boxes)})")
        ax.axis("off")

    fig.suptitle(title + " - green: true boxes, red: predictions (conf >= 0.25)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT + "/" + out_name, dpi=110)
    plt.close(fig)
    print("Saved", OUT + "/" + out_name)


# ---------- Part 4: make the 3 figures ----------
os.makedirs(OUT, exist_ok=True)
classical_figure()

model = YOLO(WEIGHTS)
prediction_figure(model, "data/yolo/images/test", "rome_predictions.png", "Rome test set")
prediction_figure(model, "data/rdd_czech_yolo/images/test", "czech_predictions.png",
                  "Czech images (domain shift)")
