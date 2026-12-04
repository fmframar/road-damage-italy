"""Step 9: Gradio web app: upload a road image (or a short video) and get the detected road damage.

Two tabs:
  - Image: boxes on one image, count per class, time of each step of the pipeline
  - Video: boxes on every frame + TRACKING: each damage gets an ID that stays the same
           from frame to frame, so every damage is counted only once

Usage:   python app.py
It prints a public link (share=True) that works from any browser, also on Colab.
Input:   the trained weights in weights/ and (optionally) example images in examples/
"""
import os
import shutil
import subprocess
import tempfile
import time

import cv2
import gradio as gr
import torch
from ultralytics import YOLO

# ---------- Part 1: load the models once, when the app starts (not at every click) ----------
# Two fine-tuned YOLO11n models (same network, different input size):
# name shown in the app -> (weights file, image size used in training)
MODEL_FILES = {
    "YOLO11n 640 - fast": ("weights/yolo11n_640.pt", 640),
    "YOLO11n 1280 - more accurate": ("weights/yolo11n_1280.pt", 1280),
}
DEFAULT_MODEL = "YOLO11n 640 - fast"

MODELS = {}                                  # name -> (loaded model, image size)
for name, (path, imgsz) in MODEL_FILES.items():
    MODELS[name] = (YOLO(path), imgsz)

if torch.cuda.is_available():
    DEVICE = "GPU"
else:
    DEVICE = "CPU"

# Example images from the Rome TEST set (never seen during training)
EXAMPLE_FILES = [
    "examples/shadow.jpg",          # strong building shadow on the road
    "examples/manholes.jpg",        # two manholes and a crack
    "examples/pothole_cracks.jpg",  # pothole and several cracks
    "examples/manhole_cover.jpg",   # manhole-like cover next to a crack
]
EXAMPLES = []
for file in EXAMPLE_FILES:
    if os.path.exists(file):        # skip the missing files
        EXAMPLES.append(file)

MAX_SECONDS = 30                    # longer videos are cut (to keep the waiting time short)


# ---------- Part 2: the function called when the user clicks "Detect damage" ----------
def detect(image, model_name, conf):
    """image: PIL image from the user; model_name: key of MODELS;
    conf: confidence threshold (0-1): boxes with a lower confidence are not shown.
    Returns: image with boxes, table of counts per class, timing text."""
    if image is None:
        return None, [], "Please upload an image first."

    model, imgsz = MODELS[model_name]

    # predict() does the whole pipeline:
    #   image -> resized tensor [1, 3, H, W] with values in [0, 1]
    #   -> network -> raw boxes -> NMS (removes duplicate boxes) -> final boxes
    result = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]

    # plot() draws the boxes and returns the image with the colours in the order BGR (OpenCV),
    # the browser wants RGB: [:, :, ::-1] reverses the 3 colour channels
    annotated = result.plot()[:, :, ::-1]

    # count the detections of each class
    counts = {}
    for class_name in model.names.values():  # model.names = {0: "pothole", 1: "crack", 2: "manhole"}
        counts[class_name] = 0
    for cls in result.boxes.cls.tolist():    # class number of every detected box
        counts[model.names[int(cls)]] += 1
    table = []
    for class_name, n in counts.items():
        table.append([class_name, n])

    # time of each step of the pipeline, in milliseconds
    pre = result.speed["preprocess"]
    net = result.speed["inference"]
    post = result.speed["postprocess"]
    timing = (f"{pre + net + post:.0f} ms on {DEVICE} = "
              f"{pre:.0f} pre-processing + {net:.0f} network + {post:.0f} post-processing")

    return annotated, table, timing


# ---------- Part 3: the function called when the user clicks "Analyse video" ----------
def detect_video(video_path, model_name, conf):
    """video_path: file uploaded by the user; model_name: key of MODELS; conf: confidence threshold.
    Returns: annotated video, table of UNIQUE damages per class, timing text."""
    if video_path is None:
        return None, [], "Please upload a video first."

    weights, imgsz = MODEL_FILES[model_name]
    # a fresh copy of the model for every video, so the tracker starts from zero
    # (otherwise the IDs of the previous video would continue)
    model = YOLO(weights)

    # open the video and read its properties
    reader = cv2.VideoCapture(video_path)
    fps = reader.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30                                     # some files do not say it: assume 30
    width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * MAX_SECONDS)

    # the annotated frames are written in a new video file
    raw_path = os.path.join(tempfile.gettempdir(), "road_damage_raw.mp4")
    out_path = os.path.join(tempfile.gettempdir(), "road_damage_video.mp4")
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # class name -> set of track IDs seen (a set keeps each ID only once)
    seen = {}
    for class_name in model.names.values():
        seen[class_name] = set()

    n_frames = 0
    start = time.time()
    while n_frames < max_frames:
        ok, frame = reader.read()                    # frame = one image, BGR colours
        if not ok:                                   # no more frames: end of the video
            break
        # track() = predict() + tracking: it links each box to the boxes of the previous
        # frames and gives it an ID. persist=True: remember the previous frames.
        result = model.track(frame, conf=conf, imgsz=imgsz, persist=True,
                             tracker="bytetrack.yaml", verbose=False)[0]
        writer.write(result.plot())                  # plot() gives BGR, like OpenCV wants

        if result.boxes.id is not None:              # None when no box is tracked in this frame
            for cls, track_id in zip(result.boxes.cls.tolist(), result.boxes.id.tolist()):
                seen[model.names[int(cls)]].add(int(track_id))
        n_frames += 1

    elapsed = time.time() - start
    reader.release()
    writer.release()

    # The browser cannot play the "mp4v" format written by OpenCV:
    # ffmpeg converts it to H.264, the format every browser can play.
    if shutil.which("ffmpeg") is not None:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw_path,
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", out_path])
    else:
        out_path = raw_path                          # no ffmpeg: give the file as it is

    table = []
    for class_name, ids in seen.items():
        table.append([class_name, len(ids)])         # number of DIFFERENT IDs = number of damages

    if n_frames == 0:
        return None, [], "Could not read the video."
    timing = (f"{n_frames} frames analysed in {elapsed:.1f} s "
              f"({1000 * elapsed / n_frames:.0f} ms per frame) on {DEVICE}")
    return out_path, table, timing


# ---------- Part 4: page layout ----------
with gr.Blocks(title="Road Damage Detection") as demo:
    gr.Markdown(
        "# Road Damage Detection on Italian Roads\n"
        "Upload a road image or a short video: a YOLO11n network, "
        "pretrained on COCO and fine-tuned on Italian roads, finds "
        "**potholes**, **cracks** and **manholes**."
    )

    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column():                    # left column: inputs
                # sources: only upload a file or paste from the clipboard (no webcam: it does not film roads)
                image_in = gr.Image(type="pil", label="Road image", sources=["upload", "clipboard"])
                model_in = gr.Radio(list(MODELS.keys()), value=DEFAULT_MODEL, label="Model")
                conf_in = gr.Slider(0.05, 0.90, value=0.25, step=0.05, label="Confidence threshold")
                button = gr.Button("Detect damage", variant="primary")

            with gr.Column():                    # right column: outputs
                image_out = gr.Image(label="Detected damage")
                table_out = gr.Dataframe(headers=["class", "count"], label="Detections per class")
                time_out = gr.Textbox(label="Inference time")

        if len(EXAMPLES) > 0:
            example_rows = []
            for file in EXAMPLES:                # one example = image, model, confidence
                example_rows.append([file, DEFAULT_MODEL, 0.25])
            gr.Examples(examples=example_rows, inputs=[image_in, model_in, conf_in],
                        label="Examples from the Rome test set")

        # when the button is clicked: call detect() with the inputs, show the results in the outputs
        button.click(fn=detect, inputs=[image_in, model_in, conf_in],
                     outputs=[image_out, table_out, time_out])

    with gr.Tab("Video"):
        gr.Markdown(f"Upload a short video filmed from a car (max {MAX_SECONDS} s are analysed). "
                    "Each damage is **tracked** from frame to frame and counted only once.")
        with gr.Row():
            with gr.Column():
                video_in = gr.Video(label="Road video", sources=["upload"])   # only upload a file
                video_model_in = gr.Radio(list(MODELS.keys()), value=DEFAULT_MODEL, label="Model")
                video_conf_in = gr.Slider(0.05, 0.90, value=0.25, step=0.05,
                                          label="Confidence threshold")
                video_button = gr.Button("Analyse video", variant="primary")

            with gr.Column():
                video_out = gr.Video(label="Detected damage")
                video_table_out = gr.Dataframe(headers=["class", "different damages"],
                                               label="Damages found in the video (counted once)")
                video_time_out = gr.Textbox(label="Processing time")

        video_button.click(fn=detect_video, inputs=[video_in, video_model_in, video_conf_in],
                           outputs=[video_out, video_table_out, video_time_out])

demo.launch(share=True)     # share=True gives a public link (needed on Colab)
