"""Step 1: download the Italian road damage dataset from Zenodo and unzip it.

Dataset: Giordani et al., "Road Damage Dataset: Potholes, Cracks and Manholes"
         Zenodo record 17834373, https://doi.org/10.5281/zenodo.17834373 (license CC BY 4.0)

Usage:   python scripts/download_data.py
Result:  data/raw/archive.zip + the unzipped images and labels inside data/raw/
"""
import os
import zipfile

import requests

RECORD_URL = "https://zenodo.org/api/records/17834373"   # Zenodo API page of the dataset
OUT_DIR = "data/raw"                                    # where the files are saved

os.makedirs(OUT_DIR, exist_ok=True)   # create the folder (no error if it already exists)

# 1. Ask Zenodo which files the dataset contains (the answer is a JSON dictionary)
answer = requests.get(RECORD_URL, timeout=30)
answer.raise_for_status()             # stop with an error if Zenodo did not answer correctly
files = answer.json()["files"]
print("Files in record:", [f["key"] for f in files])

for f in files:
    name = f["key"]                   # file name, e.g. "archive.zip"
    url = f["links"]["self"]          # download link of the file
    size = f["size"]                  # expected size in bytes
    path = os.path.join(OUT_DIR, name)

    # 2. Download the file, unless we already have the COMPLETE file
    #    (a half-downloaded file has the wrong size, so it is downloaded again)
    if os.path.exists(path) and os.path.getsize(path) == size:
        print(name, "already downloaded, skipping")
    else:
        print("Downloading", name, f"({size / 1e6:.0f} MB) ...")
        response = requests.get(url, stream=True, timeout=60)   # stream = download in pieces
        response.raise_for_status()
        with open(path, "wb") as out:                           # "wb" = write bytes
            for piece in response.iter_content(chunk_size=1024 * 1024):   # 1 MB at a time
                out.write(piece)

    # 3. Unzip the archive into data/raw/
    if name.endswith(".zip"):
        print("Unzipping", name, "...")
        with zipfile.ZipFile(path) as z:
            z.extractall(OUT_DIR)

print("Done. Data in", OUT_DIR)
