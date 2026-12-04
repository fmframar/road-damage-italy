"""Step 7: speed and size benchmark: how heavy and how fast is each model?

For each model we measure, on the same 50 Rome test images, one image at a time
(like the app does):
  - size: number of parameters, GFLOPs (operations per image), weights file in MB
  - time of each step of the pipeline: pre-processing, network, post-processing
  - on CPU (a cheap device without GPU) and, if available, on GPU

Usage:   python scripts/benchmark.py <runs folder>
Example: python scripts/benchmark.py /content/drive/MyDrive/road-damage/runs_kaggle
Input:   <runs folder>/yolo11n_640 and yolo11n_1280 (step 4), data/yolo/images/test (step 2)
Result:  a table printed on screen and saved as <runs folder>/benchmark.csv
"""
import os
import sys

import pandas as pd
import torch
from ultralytics import YOLO, YOLOWorld
from ultralytics.utils.torch_utils import get_flops

if len(sys.argv) > 1:
    RUNS = sys.argv[1]
else:
    RUNS = "runs"
IMAGES_DIR = "data/yolo/images/test"
N_IMAGES = 50          # images used for timing
N_WARMUP = 5           # the first runs are slower (memory allocation): not counted

# model name -> (weights file, input image size)
MODELS = {
    "YOLO11n 640": (RUNS + "/yolo11n_640/weights/best.pt", 640),
    "YOLO11n 1280": (RUNS + "/yolo11n_1280/weights/best.pt", 1280),
    "YOLO-World s (zero-shot)": ("yolov8s-worldv2.pt", 640),
}
WORLD_PROMPTS = ["pothole in the road", "crack in the asphalt", "manhole cover"]  # best on validation

# always test on the CPU; on the GPU only if there is one
DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda:0")

# the first 50 test images (always the same ones, in alphabetical order)
paths = []
for file in sorted(os.listdir(IMAGES_DIR))[:N_IMAGES]:
    paths.append(IMAGES_DIR + "/" + file)


def mean(values):
    return sum(values) / len(values)


rows = []
for name, (weights, imgsz) in MODELS.items():
    # ---------- load the model ----------
    if "World" in name:
        model = YOLOWorld(weights)
        model.set_classes(WORLD_PROMPTS)     # text -> vectors, computed once here
    else:
        model = YOLO(weights)

    # ---------- size ----------
    n_params = 0
    for p in model.model.parameters():       # every weight tensor of the network
        n_params += p.numel()                # numel = number of numbers in the tensor
    gflops = get_flops(model.model, imgsz)   # billions of operations for one image
    file_mb = os.path.getsize(weights) / 1e6

    # ---------- speed ----------
    for device in DEVICES:
        for path in paths[:N_WARMUP]:        # warm-up, not measured
            model.predict(path, imgsz=imgsz, device=device, verbose=False)

        pre = []
        net = []
        post = []
        for path in paths:
            result = model.predict(path, imgsz=imgsz, device=device, verbose=False)[0]
            pre.append(result.speed["preprocess"])     # milliseconds
            net.append(result.speed["inference"])
            post.append(result.speed["postprocess"])

        total = mean(pre) + mean(net) + mean(post)
        if device == "cpu":
            device_name = "CPU"
        else:
            device_name = "GPU"
        rows.append({
            "model": name,
            "device": device_name,
            "params (M)": n_params / 1e6,
            "GFLOPs": gflops,
            "file (MB)": file_mb,
            "pre (ms)": mean(pre),
            "network (ms)": mean(net),
            "post (ms)": mean(post),
            "total (ms)": total,
            "images/s": 1000 / total,          # 1000 ms = 1 second
        })
        print(name, "on", device_name, ":", round(total, 1), "ms per image")

table = pd.DataFrame(rows)
print()
print(table.round(1).to_string(index=False))
table.to_csv(RUNS + "/benchmark.csv", index=False)
print()
print("Saved to", RUNS + "/benchmark.csv")
