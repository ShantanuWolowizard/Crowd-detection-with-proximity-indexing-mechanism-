#!/usr/bin/env python3
# ---- SCRIPT STARTS HERE ----

import os, sys, traceback
import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import DBSCAN
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import random
from pathlib import Path
import time

MODEL_PATH = "yolov8n.pt"
NORMAL_DIR = "/Users/shantanuchaturvedi/Documents/ML Project/normal_dataset/images"
ABNORMAL_DIR = "/Users/shantanuchaturvedi/Documents/ML Project/abnormal_filtered/images"
OUTPUT_DIR = "/Users/shantanuchaturvedi/Documents/ML Project/classification_metrics"
N_SAMPLES = 150
DBSCAN_EPS = 40
MIN_CLUSTER_SIZE_FOR_ABNORMAL = 4
CONGESTION_MEAN_DIST_THRESH = 80.0

os.makedirs(OUTPUT_DIR, exist_ok=True)

def safe_list_images(folder):
    p = Path(folder)
    if not p.exists():
        print(f"[ERROR] folder not found: {folder}")
        return []
    return [str(x) for x in sorted(p.iterdir()) if x.suffix.lower() in (".jpg",".jpeg",".png")]

def predict_verdict_from_image(img, model):
    results = model.predict(img, device="mps", imgsz=640, conf=0.25, verbose=False)
    res = results[0]

    centroids = []
    for b in res.boxes:
        cls = int(b.cls[0])
        if cls == 0:
            x1,y1,x2,y2 = b.xyxy[0].cpu().numpy()
            centroids.append([(x1+x2)/2, (y1+y2)/2])

    if len(centroids)==0:
        return "NORMAL"

    pts = np.array(centroids)
    labels = DBSCAN(eps=DBSCAN_EPS, min_samples=1).fit_predict(pts)
    cluster_sizes = {}
    for l in labels:
        cluster_sizes[l] = cluster_sizes.get(l, 0)+1

    if max(cluster_sizes.values()) >= MIN_CLUSTER_SIZE_FOR_ABNORMAL:
        return "ABNORMAL"

    if len(pts)>1:
        dists=[]
        for i in range(len(pts)):
            for j in range(i+1,len(pts)):
                dists.append(np.linalg.norm(pts[i]-pts[j]))
        if np.mean(dists)<CONGESTION_MEAN_DIST_THRESH:
            return "ABNORMAL"

    return "NORMAL"

def main():
    print("Starting VERBOSE classification metrics\n")

    normal_imgs = safe_list_images(NORMAL_DIR)
    abnormal_imgs = safe_list_images(ABNORMAL_DIR)

    half = N_SAMPLES//2
    normal_sample = random.sample(normal_imgs, min(len(normal_imgs),half))
    abnormal_sample = random.sample(abnormal_imgs,min(len(abnormal_imgs),half))

    samples = [(p,"NORMAL") for p in normal_sample] + [(p,"ABNORMAL") for p in abnormal_sample]
    random.shuffle(samples)

    print(f"Total images selected: {len(samples)}")

    model = YOLO(MODEL_PATH)

    y_true=[]
    y_pred=[]

    for idx,(path,label) in enumerate(samples,1):
        print(f"[{idx}/{len(samples)}] {os.path.basename(path)} TRUE={label} ...",end=" ")
        img=cv2.imread(path)
        if img is None:
            print("FAILED READ")
            y_true.append(label); y_pred.append("NORMAL")
            continue
        pred=predict_verdict_from_image(img,model)
        print("PRED=",pred)
        y_true.append(label); y_pred.append(pred)

    print("\nGenerating final reports...")

    rep=classification_report(y_true,y_pred,digits=4)
    with open(f"{OUTPUT_DIR}/classification_report.txt","w") as f: f.write(rep)
    print(rep)

    cm=confusion_matrix(y_true,y_pred,labels=["NORMAL","ABNORMAL"])
    plt.figure(figsize=(5,4))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["NORMAL","ABNORMAL"],yticklabels=["NORMAL","ABNORMAL"])
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png",dpi=150,bbox_inches="tight")
    plt.close()

    print("\nDONE. Results stored in:",OUTPUT_DIR)

if __name__=="__main__":
    main()

# ---- SCRIPT END ----
