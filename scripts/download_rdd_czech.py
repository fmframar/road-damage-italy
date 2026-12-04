"""Step 3a: download the Czech part of RDD2022 from FigShare and unzip it.

Dataset: Arya et al., "RDD2022 - The multi-national Road Damage Dataset released through CRDDC'2022"
         FigShare article 21431547

RDD2022 is ONE zip of 13.26 GB, with one zip per country inside.
We download it, take out only Czech.zip, and delete the big file to free the disk.
If data/Czech.zip already exists (e.g. copied from Google Drive), the download is skipped.

Usage:   python scripts/download_rdd_czech.py          (asks before downloading 13 GB)
         python scripts/download_rdd_czech.py --yes    (no question, e.g. in a notebook)
Result:  data/Czech.zip + the unzipped images and XML labels in data/rdd_czech/
"""
import os
import shutil
import sys
import zipfile

import requests

FILES_URL = "https://api.figshare.com/v2/articles/21431547/files"   # list of the files of the dataset
BIG_ZIP = "data/RDD2022.zip"        # the whole dataset (13.26 GB), deleted at the end
CZECH_ZIP = "data/Czech.zip"        # the only part we need
OUT_DIR = "data/rdd_czech"          # where Czech.zip is unzipped

os.makedirs("data", exist_ok=True)

if os.path.exists(CZECH_ZIP):
    print("Czech.zip already there, skipping the download")
else:
    # 0. Ask before downloading 13 GB (unless "--yes" was written after the script name)
    if "--yes" not in sys.argv:
        print("WARNING: this downloads the whole RDD2022 dataset (13.26 GB, a few minutes)")
        print("         and needs about 15 GB of free disk space.")
        reply = input("Continue? (y/n) ")
        if reply.strip().lower() != "y":
            print("Download cancelled.")
            sys.exit()                            # stop the script here

    # 1. Ask FigShare which files the dataset contains, and pick the zip
    answer = requests.get(FILES_URL, timeout=30)
    answer.raise_for_status()
    for f in answer.json():
        if f["name"].endswith(".zip"):           # "RDD2022_released_through_CRDDC2022.zip"
            url = f["download_url"]
            size = f["size"]

    # 2. Download the big zip (skip if we already have the COMPLETE file)
    if os.path.exists(BIG_ZIP) and os.path.getsize(BIG_ZIP) == size:
        print("RDD2022 zip already downloaded")
    else:
        print(f"Downloading RDD2022 ({size / 1e9:.1f} GB), this takes a few minutes ...")
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        downloaded = 0
        next_print = 1e9                          # print the progress every 1 GB
        with open(BIG_ZIP, "wb") as out:
            for piece in response.iter_content(chunk_size=1024 * 1024):   # 1 MB at a time
                out.write(piece)
                downloaded += len(piece)
                if downloaded >= next_print:
                    print(f"  {downloaded / 1e9:.0f} GB")
                    next_print += 1e9

    # 3. Take out ONLY Czech.zip (without unzipping the other countries)
    with zipfile.ZipFile(BIG_ZIP) as z:
        for member in z.namelist():               # every file inside the big zip
            if member.endswith("Czech.zip"):
                print("Extracting", member, "...")
                with z.open(member) as source, open(CZECH_ZIP, "wb") as target:
                    shutil.copyfileobj(source, target)

    os.remove(BIG_ZIP)                            # free 13 GB of disk
    print("Deleted the big zip")

# 4. Unzip Czech.zip into data/rdd_czech/
print("Unzipping Czech.zip ...")
with zipfile.ZipFile(CZECH_ZIP) as z:
    z.extractall(OUT_DIR)
print("Done. Data in", OUT_DIR)
