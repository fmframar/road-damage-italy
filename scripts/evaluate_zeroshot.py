"""Step 6: zero-shot baseline with YOLO-World (no training on our data).

YOLO-World finds objects described with WORDS (text prompts): it was pretrained on large
image-text datasets, and it uses a CLIP text encoder to turn each prompt into a vector.
Question: do we really need fine-tuning, or can a model that "understands" text
find road damage on its own?

Rules for a fair comparison:
  1. try a few prompt sets (different words for the same 3 classes)
  2. choose the best prompt set on the VALIDATION split
  3. use the TEST split only once, with the chosen prompts

Usage:   python scripts/evaluate_zeroshot.py
Input:   data/yolo/ (made by step 2)
Result:  the metrics printed on screen (validation for each prompt set, then test)
"""
import os

from ultralytics import YOLOWorld

DATA_DIR = os.path.abspath("data/yolo")    # Rome dataset made by prepare_data.py
CLASSES = ["pothole", "crack", "manhole"]  # dataset class order (numbers 0, 1, 2)

# Each prompt set describes the 3 classes, in the SAME order as CLASSES
PROMPT_SETS = {
    "simple":      ["pothole", "crack", "manhole"],
    "descriptive": ["pothole in the road", "crack in the asphalt", "manhole cover"],
    "synonyms":    ["hole in the road", "road crack", "sewer cover"],
}


# ---------- Part 1: helper functions ----------
def write_yaml(prompts, yaml_path):
    """Same images and labels as data/yolo, but the class names are the prompts.
    This way the validator and the model always use the same words."""
    with open(yaml_path, "w") as f:
        f.write("path: " + DATA_DIR + "\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("names:\n")
        for i, prompt in enumerate(prompts):
            f.write(f"  {i}: {prompt}\n")


def evaluate(prompts, split):
    """Run YOLO-World with these prompts on one split ("val" or "test"). Returns the metrics."""
    yaml_path = "data/yolo_world.yaml"
    write_yaml(prompts, yaml_path)
    model = YOLOWorld("yolov8s-worldv2.pt")   # a fresh model every time (no leftovers from other prompts)
    model.set_classes(prompts)                 # text prompts -> text vectors (CLIP)
    return model.val(data=yaml_path, split=split, imgsz=640, verbose=False, plots=False)


def print_row(name, metrics):
    """One line: prompt set name, mAP50, mAP50-95 and the AP50 of each class."""
    text = name + ":  mAP50 = " + f"{metrics.box.map50:.3f}" + "  mAP50-95 = " + f"{metrics.box.map:.3f}" + "  ("
    for cls_name, ap in zip(CLASSES, metrics.box.ap50):
        text += cls_name + " " + f"{ap:.3f}" + "  "
    print(text + ")")


# ---------- Part 2: choose the prompts on the validation split ----------
print("VALIDATION (to choose the prompts)")
best_name = None
best_map50 = -1.0
for name, prompts in PROMPT_SETS.items():
    metrics = evaluate(prompts, "val")
    print_row(name, metrics)
    if metrics.box.map50 > best_map50:        # better than the best so far: remember it
        best_name = name
        best_map50 = metrics.box.map50
print("Best prompt set on validation:", best_name)


# ---------- Part 3: final number on the test split (used only once) ----------
print()
print("TEST (final result)")
metrics = evaluate(PROMPT_SETS[best_name], "test")
print_row(best_name, metrics)
