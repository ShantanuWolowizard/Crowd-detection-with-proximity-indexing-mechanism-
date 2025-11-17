from ultralytics import YOLO
from pathlib import Path
import shutil
from PIL import Image
from math import ceil

# -----------------------------
# USER INPUT: SOURCE FOLDER
# -----------------------------
SRC = Path("/Users/shantanuchaturvedi/Documents/ML Project/abnormal")
OUT = SRC.parent / "abnormal_filtered_fast"

# -----------------------------
# SETTINGS (optimized for speed)
# -----------------------------
MODEL_NAME = "yolov8n.pt"   # fastest
DEVICE = "mps"              # Apple GPU
BATCH = 16
IMGSZ = 416
MIN_PEOPLE = 5

# -----------------------------

OUT_IMG = OUT / "images"
OUT_LBL = OUT / "labels"
OUT_IMG.mkdir(parents=True, exist_ok=True)
OUT_LBL.mkdir(parents=True, exist_ok=True)

print("Loading YOLO model...")
model = YOLO(MODEL_NAME)

print("Collecting images...")
images = [str(p) for p in SRC.glob("*") if p.suffix.lower() in (".jpg",".jpeg",".png")]
total = len(images)
print(f"Found {total} images.")

n_batches = ceil(total / BATCH)

print("Starting fast batch inference...")
for i in range(n_batches):
    batch = images[i*BATCH:(i+1)*BATCH]

    results = model(
        batch,
        device=DEVICE,
        imgsz=IMGSZ,
        batch=BATCH,
        conf=0.25,
        verbose=False
    )

    for img_path, res in zip(batch, results):

        # Extract people boxes only
        boxes = []
        if hasattr(res, "boxes"):
            for b in res.boxes:
                if int(b.cls[0]) == 0:  # person
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    boxes.append((x1, y1, x2, y2))

        # Filter by MIN_PEOPLE
        if len(boxes) >= MIN_PEOPLE:
            src_path = Path(img_path)
            dest_img = OUT_IMG / src_path.name
            shutil.copy2(src_path, dest_img)

            with Image.open(src_path) as im:
                W, H = im.size

            # Save YOLO annotation
            label_path = OUT_LBL / (src_path.stem + ".txt")
            with open(label_path, "w") as f:
                for (x1,y1,x2,y2) in boxes:
                    cx = (x1+x2)/2 / W
                    cy = (y1+y2)/2 / H
                    w = (x2-x1) / W
                    h = (y2-y1) / H
                    f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

print("\n✔ FAST FILTERING COMPLETE")
print("Filtered images saved to:", OUT_IMG)
print("Labels saved to:", OUT_LBL)
