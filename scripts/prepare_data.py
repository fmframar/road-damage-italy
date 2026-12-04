"""Step 2: convert the Rome dataset to YOLO format and split it into train / val / test.

Usage:   python scripts/prepare_data.py
Input:   data/raw/data/images/*.jpg  and  data/raw/data/labels/*.txt   (made by step 1)
Result:  data/yolo/images/{train,val,test}/, data/yolo/labels/{train,val,test}/, data/yolo/data.yaml
"""
import os
import random
import shutil

RAW = "data/raw/data"      # where the downloaded data is
OUT = "data/yolo"          # where we write the YOLO-ready data
NAMES = ["pothole", "crack", "manhole"]
random.seed(42)            # same shuffle every time = same split every time


# ---------- Part 1: read one label file and convert it ----------
def read_label(path):
    """Each line: class + 4 corners (8 numbers). Return: class, cx, cy, w, h."""
    boxes = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 0:             # skip empty lines
                continue
            cls = int(parts[0])
            nums = [float(x) for x in parts[1:]]
            xs = nums[0::2]                 # numbers in position 0, 2, 4, 6 = x of the corners
            ys = nums[1::2]                 # numbers in position 1, 3, 5, 7 = y of the corners
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            cx = (x_min + x_max) / 2        # center
            cy = (y_min + y_max) / 2
            w = x_max - x_min               # size
            h = y_max - y_min
            boxes.append((cls, cx, cy, w, h))
    return boxes


# ---------- Part 2: decide the group of an image ----------
def group_of(name):
    """Images taken close in time look almost the same, so they must stay
    together in the same split. Three kinds of names:
      vlcsnap-00081                     numbered video frame -> block of 20 numbers
      vlcsnap-2025-02-19-14h00m39s870   video frame with time -> 5-minute window
      20250216_164325                   phone photo -> whole day
    """
    if name.startswith("vlcsnap") and name[8:13].isdigit():
        # "vlcsnap-00081" -> characters 8 to 12 = "00081" -> 81 // 20 = block 4
        return "num_" + str(int(name[8:13]) // 20)
    elif name.startswith("vlcsnap"):
        # "vlcsnap-2025-02-19-14h00m39s870" -> day "2025-02-19", hour "14", minute 0
        day, hour, minute = name[8:18], name[19:21], int(name[22:24])
        return "vid_" + day + "_" + hour + "_" + str(minute // 5)
    else:
        # "20250216_164325" -> day "20250216"
        # (photos taken on foot: the same pothole may be photographed
        #  several times in one session, so we keep the whole day together)
        return "pho_" + name[:8]


# ---------- Part 3: read every label file and count the objects ----------
image_files = sorted(os.listdir(RAW + "/images"))
print("Images:", len(image_files))

all_boxes = {}                        # image name -> list of boxes
total = [0, 0, 0]                     # count per class
for file in image_files:
    name = file.replace(".jpg", "")
    boxes = read_label(RAW + "/labels/" + name + ".txt")
    all_boxes[name] = boxes
    for box in boxes:
        total[box[0]] += 1            # box[0] = class number
print("Objects per class:", dict(zip(NAMES, total)))
print("Paper says: pothole 1261, crack 2519, manhole 957")


# ---------- Part 4: put the images into groups, shuffle the groups ----------
groups = {}                           # group name -> list of image names
for name in all_boxes:
    g = group_of(name)
    if g not in groups:
        groups[g] = []
    groups[g].append(name)
print("Number of groups:", len(groups))

group_list = list(groups.keys())
random.shuffle(group_list)


# ---------- Part 5: fill train (70%), then val (15%), then test (15%) ----------
split_of = {}                         # image name -> "train" / "val" / "test"
count = 0                             # images already assigned
n_images = len(all_boxes)
for g in group_list:
    if count < 0.70 * n_images:
        split = "train"
    elif count < 0.85 * n_images:
        split = "val"
    else:
        split = "test"
    for name in groups[g]:            # the WHOLE group goes into the same split
        split_of[name] = split
    count += len(groups[g])


# ---------- Part 6: write the YOLO folders ----------
if os.path.exists(OUT):
    shutil.rmtree(OUT)                # delete old results, start clean

for name, split in split_of.items():
    os.makedirs(OUT + "/images/" + split, exist_ok=True)
    os.makedirs(OUT + "/labels/" + split, exist_ok=True)
    shutil.copy(RAW + "/images/" + name + ".jpg", OUT + "/images/" + split + "/")
    with open(OUT + "/labels/" + split + "/" + name + ".txt", "w") as f:
        for cls, cx, cy, w, h in all_boxes[name]:
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")   # 6 decimals


# ---------- Part 7: the config file YOLO needs ----------
with open(OUT + "/data.yaml", "w") as f:
    f.write("path: " + os.path.abspath(OUT) + "\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write("test: images/test\n")
    f.write("names:\n")
    for i, name in enumerate(NAMES):
        f.write(f"  {i}: {name}\n")


# ---------- Summary ----------
for split in ["train", "val", "test"]:
    images_in_split = [name for name in split_of if split_of[name] == split]
    per_class = [0, 0, 0]
    for name in images_in_split:
        for box in all_boxes[name]:
            per_class[box[0]] += 1
    print(split, ":", len(images_in_split), "images", dict(zip(NAMES, per_class)))
