import os, random, shutil
from pathlib import Path

DATASET = Path("/Users/shantanuchaturvedi/Documents/ML Project/final_dataset")
SUBSET = DATASET / "subset_val"

IMG_TRAIN = DATASET / "images/train"
LBL_TRAIN = DATASET / "labels/train"

SUB_IMG = SUBSET / "images"
SUB_LBL = SUBSET / "labels"

SUB_IMG.mkdir(parents=True, exist_ok=True)
SUB_LBL.mkdir(parents=True, exist_ok=True)

# Choose subset sizes
N_NORMAL = 150
N_ABNORMAL = 150

# Identify normal/abnormal by labels (person count)
normal_imgs = []
abnormal_imgs = []

for lbl in LBL_TRAIN.glob("*.txt"):
    with open(lbl, "r") as f:
        lines = f.readlines()
        count = len(lines)
    stem = lbl.stem
    img = list(IMG_TRAIN.glob(stem + ".*"))
    if not img:
        continue
    img = img[0]

    if count < 5:
        normal_imgs.append((img, lbl))
    else:
        abnormal_imgs.append((img, lbl))

random.shuffle(normal_imgs)
random.shuffle(abnormal_imgs)

normal_imgs = normal_imgs[:N_NORMAL]
abnormal_imgs = abnormal_imgs[:N_ABNORMAL]

# Copy files
for img, lbl in normal_imgs + abnormal_imgs:
    shutil.copy2(img, SUB_IMG / img.name)
    shutil.copy2(lbl, SUB_LBL / lbl.name)

print("Subset created successfully!")
print("Normal images:", len(normal_imgs))
print("Abnormal images:", len(abnormal_imgs))
print("Total:", len(normal_imgs) + len(abnormal_imgs))
print("Path:", SUBSET)
