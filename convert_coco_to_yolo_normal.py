import json
from pathlib import Path
from PIL import Image

# -------------------------------
#  INPUT PATHS (YOUR NORMAL DATA)
# -------------------------------
ROOT = Path("/Users/shantanuchaturvedi/Documents/ML Project/normal_dataset")
ANN_FILE = ROOT / "annotations.json"
IMG_DIR = ROOT / "images"
LBL_DIR = ROOT / "labels"

LBL_DIR.mkdir(exist_ok=True)

# -------------------------------
#  LOAD COCO JSON
# -------------------------------
with open(ANN_FILE, "r") as f:
    coco = json.load(f)

images_info = {img["id"]: img for img in coco["images"]}

# category_id → name mapping
categories = {c["id"]: c["name"] for c in coco["categories"]}

# -------------------------------
# PROCESS ANNOTATIONS
# -------------------------------
ann_by_img = {}
for ann in coco["annotations"]:
    img_id = ann["image_id"]
    if img_id not in ann_by_img:
        ann_by_img[img_id] = []
    ann_by_img[img_id].append(ann)

# -------------------------------
# WRITE YOLO LABELS
# -------------------------------
for img_id, img_info in images_info.items():
    file_name = img_info["file_name"]
    img_path = IMG_DIR / file_name

    if not img_path.exists():
        print(f"Skipping missing image: {file_name}")
        continue

    # get image dims
    with Image.open(img_path) as im:
        W, H = im.size

    # corresponding YOLO label file
    label_path = LBL_DIR / f"{Path(file_name).stem}.txt"

    lines = []
    for ann in ann_by_img.get(img_id, []):
        cls = ann["category_id"]

        # We only care about "person"
        if categories.get(cls, "") != "person":
            continue

        # COCO bbox = [x, y, w, h] absolute pixels
        x, y, w, h = ann["bbox"]
        cx = (x + w/2) / W
        cy = (y + h/2) / H
        ww = w / W
        hh = h / H

        lines.append(f"0 {cx:.6f} {cy:.6f} {ww:.6f} {hh:.6f}")

    # Write file (empty file means zero persons)
    with open(label_path, "w") as f:
        f.write("\n".join(lines))

print("\n-----------------------------------------")
print("✔ Normal dataset COCO → YOLO conversion done.")
print("Labels stored in:", LBL_DIR)
print("-----------------------------------------")
