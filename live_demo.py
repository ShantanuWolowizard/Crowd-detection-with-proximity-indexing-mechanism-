# live_demo.py
from ultralytics import YOLO
import cv2

MODEL = "yolov8n.pt"  # pretrained tiny
VIDEO = "/Users/shantanuchaturvedi/Documents/ML Project/video.mov"  # or 0 for webcam
CONF = 0.25
IMGSZ = 640
DEVICE = "mps"

model = YOLO(MODEL)
cap = cv2.VideoCapture(VIDEO)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    res = model.predict(frame, device=DEVICE, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    if hasattr(res, "boxes"):
        for box in res.boxes:
            cls = int(box.cls[0])
            if cls != 0:  # only person class
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"person {conf:.2f}", (x1, max(0,y1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    cv2.imshow("Live Demo", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
