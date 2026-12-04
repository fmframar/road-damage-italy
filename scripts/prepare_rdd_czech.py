"""Step 3: convert the Czech part of RDD2022 (Pascal VOC XML) to YOLO format.

We use it ONLY as an out-of-domain test set: the model is trained on Rome
and then evaluated on Czech roads. RDD has no manhole labels, so only
the two shared classes (pothole, crack) are evaluated.

Usage:   python scripts/prepare_rdd_czech.py
Input:   data/rdd_czech/Czech/train/images/*.jpg  and  .../annotations/xmls/*.xml
         (Czech.zip from RDD2022, unzipped into data/rdd_czech/)
Result:  data/rdd_czech_yolo/images/test/, data/rdd_czech_yolo/labels/test/, data/rdd_czech_yolo/data.yaml
"""
import os
import shutil
import xml.etree.ElementTree as ET   # standard library XML reader

from PIL import Image                # installed together with ultralytics

RAW = "data/rdd_czech/Czech/train"   # only "train" has labels (the RDD test labels are not public)
OUT = "data/rdd_czech_yolo"          # where we write the YOLO-ready data
NAMES = ["pothole", "crack", "manhole"]   # SAME order as the Italian dataset

# RDD class name -> our class number
CLASS_MAP = {
    "D00": 1,   # longitudinal crack -> crack
    "D10": 1,   # transverse crack   -> crack
    "D20": 1,   # alligator crack    -> crack
    "D40": 0,   # pothole            -> pothole
}


# ---------- Part 1: read one XML file and convert its boxes ----------
# One object in the XML file looks like this (coordinates in PIXELS):
#   <object>
#     <name>D00</name>
#     <bndbox> <xmin>120</xmin> <ymin>300</ymin> <xmax>180</xmax> <ymax>420</ymax> </bndbox>
#   </object>
def read_xml(xml_path, img_w, img_h):
    """Return the converted boxes [(class, cx, cy, w, h), ...] normalized to 0-1,
    and the RDD names of ALL the objects found (to count them)."""
    boxes = []
    rdd_names = []
    root = ET.parse(xml_path).getroot()      # the whole XML file as a tree
    for obj in root.findall("object"):       # every <object> in the file
        rdd_name = obj.find("name").text.strip()
        rdd_names.append(rdd_name)
        if rdd_name not in CLASS_MAP:        # other damage types (e.g. D44, Repair): skip
            continue
        box = obj.find("bndbox")
        x_min = float(box.find("xmin").text)
        y_min = float(box.find("ymin").text)
        x_max = float(box.find("xmax").text)
        y_max = float(box.find("ymax").text)
        cx = (x_min + x_max) / 2 / img_w     # center, divided by the image size
        cy = (y_min + y_max) / 2 / img_h
        w = (x_max - x_min) / img_w          # size, divided by the image size
        h = (y_max - y_min) / img_h
        boxes.append((CLASS_MAP[rdd_name], cx, cy, w, h))
    return boxes, rdd_names


# ---------- Part 2: prepare the output folders ----------
if os.path.exists(OUT):
    shutil.rmtree(OUT)                       # delete old results, start clean
os.makedirs(OUT + "/images/test")
os.makedirs(OUT + "/labels/test")


# ---------- Part 3: convert every image ----------
image_files = sorted(os.listdir(RAW + "/images"))
print("Images:", len(image_files))

rdd_count = {}                 # RDD name -> how many boxes
total = [0, 0, 0]              # our classes -> how many boxes
empty = 0                      # images with no damage at all
for file in image_files:
    name = os.path.splitext(file)[0]         # "Czech_000123.jpg" -> "Czech_000123"
    img_path = RAW + "/images/" + file
    img_w, img_h = Image.open(img_path).size # real size, read from the image

    boxes, rdd_names = read_xml(RAW + "/annotations/xmls/" + name + ".xml", img_w, img_h)
    for rdd_name in rdd_names:
        rdd_count[rdd_name] = rdd_count.get(rdd_name, 0) + 1   # .get(key, 0) = 0 if not counted yet
    for box in boxes:
        total[box[0]] += 1                   # box[0] = class number
    if len(boxes) == 0:
        empty += 1

    # copy the image and write its label file (an empty file = image without damage)
    shutil.copy(img_path, OUT + "/images/test/")
    with open(OUT + "/labels/test/" + name + ".txt", "w") as out:
        for cls, cx, cy, w, h in boxes:
            out.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

print("RDD names found:", dict(sorted(rdd_count.items())))
print("Paper says: D00 988, D10 399, D20 161, D40 197")
print("After mapping:", dict(zip(NAMES, total)))
print("Images without damage:", empty)


# ---------- Part 4: the config file YOLO needs ----------
# YOLO always wants a "train" and a "val" entry: we point them to the same test images
# (they are never used for training, we only call model.val(split="test")).
with open(OUT + "/data.yaml", "w") as f:
    f.write("path: " + os.path.abspath(OUT) + "\n")
    f.write("train: images/test\n")
    f.write("val: images/test\n")
    f.write("test: images/test\n")
    f.write("names:\n")
    for i, name in enumerate(NAMES):
        f.write(f"  {i}: {name}\n")
print("Done. Data in", OUT)
