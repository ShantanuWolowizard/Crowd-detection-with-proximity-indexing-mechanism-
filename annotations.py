from ultralytics import YOLO
from pathlib import Path
from PIL import Image

# ---------------------------------------------------
# SET YOUR FOLDER PATHS
# ---------------------------------------------------
IMAGES_DIR = Path("/Users/shantanuchaturvedi/Documents/ML Project/abnormal_filtered/images")
LABELS_DIR = Path("/Users/shantanuchaturvedi/Documents/ML Project/abnormal_filtered/labels")

LABELS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------
# YOLO MODEL
# ---------------------------------------------------
model = YOLO("yolov8n.pt")      # tiny & fast
DEVICE = "mps"                  # M2 GPU (fallback: change to "cpu")

# ---------------------------------------------------
# PROCESS ONLY FIRST 20 IMAGES
# ---------------------------------------------------
image_list = sorted([p for p in IMAGES_DIR.glob("*") if p.suffix.lower() in [".jpg", ".png", ".jpeg"]])
image_list = image_list[:20]

print(f"Processing {len(image_list)} images…\n")

for img_path in image_list:
    # Run detection
    result = model.predict(
        source=str(img_path),
        device=DEVICE,
        conf=0.25,
        imgsz=640,
        verbose=False
    )[0]

    # Load image size
    with Image.open(img_path) as im:
        W, H = im.size

    # Write YOLO label
    label_path = LABELS_DIR / (img_path.stem + ".txt")
    with open(label_path, "w") as f:
        if hasattr(result, "boxes"):
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls != 0:  # keep only 'person'
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = (x1 + x2) / 2 / W
                cy = (y1 + y2) / 2 / H
                w  = (x2 - x1) / W
                h  = (y2 - y1) / H

                f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

print("\n----------------------------------------")
print("✔ TEST COMPLETE — 20 images processed.")
print("Check your labels folder:")
print(LABELS_DIR)
print("----------------------------------------")
