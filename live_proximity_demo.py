#!/usr/bin/env python3
"""
Demo script — improved ALERT logic + clear NORMAL/ABNORMAL verdict.
- ALERT = True if majority of clusters are unstable across a short window.
- ABNORMAL = True if any cluster size >= CLUSTER_ALERT_SIZE (density rule).
- Both ALERT and VERDICT always shown on screen.
"""

import argparse
import time
from collections import deque, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import DBSCAN

# -----------------------
# DEMO PARAMETERS
# -----------------------

DEFAULT_IMGSZ = 640

EPS_FRAC = 0.06            # fraction of diagonal => cluster eps (pixels)
MIN_CLUSTER_SIZE = 1
CLUSTER_ALERT_SIZE = 4     # cluster >= 4 -> ABNORMAL

VERDICT_DELAY_SECONDS = 1.0
FPS_EST = 12.0
VERDICT_FRAMES = int(VERDICT_DELAY_SECONDS * FPS_EST)

RUNNING_DISPLACEMENT_THRESH = 8.0
CONGESTION_NND_THRESH = 120.0

# Cluster instability thresholds (tuneable)
CLUSTER_MATCH_MAX_DIST_FRAC = 0.25  # match clusters up to 25% of diagonal
INSTABILITY_DISP_THRESH = 8.0       # px/frame displacement to consider cluster unstable
UNSTABLE_FRACTION_THRESH = 0.5      # fraction of clusters unstable -> ALERT

MAX_BUFFER = max(VERDICT_FRAMES, 30)

# -----------------------
# Helpers
# -----------------------

def xyxy_to_centroid(xyxy):
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def pairwise_distances(a, b=None):
    a = np.asarray(a)
    if b is None:
        b = a
    else:
        b = np.asarray(b)
    if a.size == 0 or b.size == 0:
        return np.array([[]])
    diff = a[:, None, :2] - b[None, :, :2]
    return np.linalg.norm(diff, axis=-1)


def compute_nearest_neighbor_distances(centroids):
    if len(centroids) <= 1:
        return []
    pts = np.array(centroids)
    d = pairwise_distances(pts)
    np.fill_diagonal(d, np.inf)
    nearest = np.min(d, axis=1)
    return nearest.tolist()


def match_centroids(prev, cur, max_dist=50):
    """
    Greedy match prev -> cur centroids by nearest neighbor within max_dist.
    Returns prev_to_cur dict and cur_to_prev dict.
    """
    if len(prev) == 0 or len(cur) == 0:
        return {}, {}
    prev = np.array(prev)
    cur = np.array(cur)
    d = pairwise_distances(prev, cur)
    prev_to_cur = {}
    cur_used = set()
    for i in range(d.shape[0]):
        j = np.argmin(d[i])
        if d[i, j] <= max_dist and j not in cur_used:
            prev_to_cur[i] = j
            cur_used.add(j)
    cur_to_prev = {v: k for k, v in prev_to_cur.items()}
    return prev_to_cur, cur_to_prev


# -----------------------
# Cluster-level helpers
# -----------------------

def cluster_centroids_and_sizes(centroids, labels):
    """Return list of (cluster_centroid, cluster_size, label) ignoring noise label -1"""
    d = {}
    for c, l in zip(centroids, labels):
        if l == -1:
            continue
        d.setdefault(l, []).append(c)
    out = []
    for lab, pts in d.items():
        arr = np.array(pts)
        centroid = arr.mean(axis=0).tolist()
        size = int(len(pts))
        out.append({"label": lab, "centroid": centroid, "size": size})
    return out


def match_clusters(prev_clusters, cur_clusters, max_dist):
    """
    Match clusters between frames by centroids (greedy).
    prev_clusters/cur_clusters are lists of dict with keys 'label','centroid','size'.
    Returns list of tuples (prev_idx, cur_idx).
    """
    prev_pts = [c["centroid"] for c in prev_clusters]
    cur_pts = [c["centroid"] for c in cur_clusters]
    if not prev_pts or not cur_pts:
        return []
    d = pairwise_distances(np.array(prev_pts), np.array(cur_pts))
    matches = []
    used_cur = set()
    for i in range(d.shape[0]):
        j = int(np.argmin(d[i]))
        if d[i, j] <= max_dist and j not in used_cur:
            matches.append((i, j))
            used_cur.add(j)
    return matches


# -----------------------
# Main realtime function
# -----------------------

def run_live(model_path, source, device="mps", imgsz=640, out_video=None, fps_est=12.0):
    print("SCRIPT STARTED SUCCESSFULLY")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    real_fps = cap.get(cv2.CAP_PROP_FPS) or fps_est
    verdict_frames = max(3, int(VERDICT_DELAY_SECONDS * real_fps))

    writer = None
    if out_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_video, fourcc, real_fps, (w, h))

    # buffers
    centroids_buffer = deque(maxlen=MAX_BUFFER)
    clusters_buffer = deque(maxlen=MAX_BUFFER)         # cluster labels for points
    cluster_meta_buffer = deque(maxlen=MAX_BUFFER)     # cluster-level dict per frame

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        diag = (w*w + h*h) ** 0.5
        eps_px = EPS_FRAC * diag
        max_cluster_match_dist = CLUSTER_MATCH_MAX_DIST_FRAC * diag

        # run model inference on single frame
        results = model.predict(frame, device=device, imgsz=imgsz, conf=0.25, verbose=False)
        res = results[0]
        bboxes = []
        centroids = []
        if hasattr(res, "boxes"):
            for b in res.boxes:
                # class 0 = person
                if int(b.cls[0]) != 0:
                    continue
                xyxy = b.xyxy[0].cpu().numpy()
                bboxes.append(xyxy.tolist())
                centroids.append(xyxy_to_centroid(xyxy))

        # cluster points with DBSCAN
        if len(centroids) > 0:
            pts = np.array(centroids)
            labels = DBSCAN(eps=max(1.0, eps_px), min_samples=MIN_CLUSTER_SIZE).fit(pts).labels_.tolist()
        else:
            labels = []

        # cluster-level metadata
        cluster_meta = cluster_centroids_and_sizes(centroids, labels)
        centroids_buffer.append(centroids)
        clusters_buffer.append(labels)
        cluster_meta_buffer.append(cluster_meta)

        # per-frame stats
        # check big cluster for ABNORMAL
        any_big_cluster = any(c["size"] >= CLUSTER_ALERT_SIZE for c in cluster_meta)
        nnd = compute_nearest_neighbor_distances(centroids)
        mean_nnd = float(np.mean(nnd)) if len(nnd) > 0 else float('inf')

        # movement detection between last two frames
        mean_disp = 0.0
        running_flag = False
        if len(centroids_buffer) >= 2:
            prev = centroids_buffer[-2]
            cur = centroids_buffer[-1]
            prev_to_cur, _ = match_centroids(prev, cur, max_dist=diag * 0.2)
            disps = []
            for i, j in prev_to_cur.items():
                pv = np.array(prev[i]); cv = np.array(cur[j])
                disps.append(np.linalg.norm(cv - pv))
            mean_disp = float(np.mean(disps)) if disps else 0.0
            if mean_disp >= RUNNING_DISPLACEMENT_THRESH:
                running_flag = True

        # ------------------------------
        # CLUSTER INSTABILITY / ALERT MECHANISM
        # We match clusters across frames (by cluster centroid) and measure mean displacement
        # Mark a cluster unstable if its mean per-frame centroid displacement > INSTABILITY_DISP_THRESH.
        # Compute fraction of clusters unstable over the recent window; if > UNSTABLE_FRACTION_THRESH => ALERT
        # ------------------------------
        alert_flag = False
        unstable_fraction = 0.0
        if len(cluster_meta_buffer) >= 2:
            # build match graph across buffer and compute per-cluster displacement means
            # strategy: match consecutive frames, accumulate displacements per matched (prev_idx -> cur_idx chain)
            cluster_tracks = {}  # track_id -> list of centroids
            next_track_id = 0

            # initialize tracks with first frame clusters
            first_meta = cluster_meta_buffer[0]
            for i, c in enumerate(first_meta):
                cluster_tracks[next_track_id] = [c["centroid"]]
                next_track_id += 1

            # keep mapping of current cluster idx to track_id for previous step
            prev_idx_to_track = {i: tid for tid, i in enumerate([])}  # empty initially
            # But we actually need to iteratively match frames:
            # We'll create tracks greedily: for frame t starting at 0, match clusters t -> t+1 and extend tracks.
            # For simplicity we re-build greedy across buffer:
            # start by assigning tracks from frame 0
            track_centroids = []
            track_ids = []
            # initialize with frame 0
            for idx, c in enumerate(cluster_meta_buffer[0]):
                track_centroids.append(c["centroid"])
                track_ids.append(next_track_id)
                cluster_tracks[next_track_id] = [c["centroid"]]
                next_track_id += 1

            # iterate subsequent frames and match current clusters to existing track_centroids
            for t in range(1, len(cluster_meta_buffer)):
                cur_meta = cluster_meta_buffer[t]
                cur_pts = [c["centroid"] for c in cur_meta]
                if not track_centroids or not cur_pts:
                    # if no existing tracks, start fresh tracks for cur clusters
                    for c in cur_meta:
                        cluster_tracks[next_track_id] = [c["centroid"]]
                        track_centroids.append(c["centroid"])
                        track_ids.append(next_track_id)
                        next_track_id += 1
                    continue

                # match existing track_centroids -> cur_pts
                d = pairwise_distances(np.array(track_centroids), np.array(cur_pts))
                used_cur = set()
                new_track_centroids = []
                new_track_ids = []
                for i_track, tid in enumerate(track_ids):
                    j = int(np.argmin(d[i_track]))
                    if d[i_track, j] <= max_cluster_match_dist and j not in used_cur:
                        # extend this track
                        cluster_tracks[tid].append(cur_pts[j])
                        used_cur.add(j)
                        new_track_centroids.append(cur_pts[j])
                        new_track_ids.append(tid)
                    else:
                        # track did not find a match in this frame (we keep the last centroid)
                        # we'll keep track centroid as-is but do not extend
                        new_track_centroids.append(track_centroids[i_track])
                        new_track_ids.append(tid)

                # any unmatched cur clusters start new tracks
                for j_idx, c in enumerate(cur_meta):
                    if j_idx not in used_cur:
                        cluster_tracks[next_track_id] = [c["centroid"]]
                        new_track_centroids.append(c["centroid"])
                        new_track_ids.append(next_track_id)
                        next_track_id += 1

                # update for next iteration
                track_centroids = new_track_centroids
                track_ids = new_track_ids

            # now compute instability: for each track, compute mean per-step displacement
            unstable_counts = 0
            valid_track_count = 0
            for tid, pts in cluster_tracks.items():
                if len(pts) < 2:
                    continue
                # compute per-step displacements
                arr = np.array(pts)
                step_d = np.linalg.norm(arr[1:] - arr[:-1], axis=1)
                mean_step_disp = float(np.mean(step_d)) if len(step_d) > 0 else 0.0
                valid_track_count += 1
                if mean_step_disp >= INSTABILITY_DISP_THRESH:
                    unstable_counts += 1

            if valid_track_count > 0:
                unstable_fraction = unstable_counts / valid_track_count
                if unstable_fraction >= UNSTABLE_FRACTION_THRESH:
                    alert_flag = True
            else:
                unstable_fraction = 0.0
                alert_flag = False

        # ------------------------------
        # FINAL verdicts
        # - ABNORMAL if any_big_cluster True OR congestion OR running
        # - ALERT if alert_flag True (cluster instability majority)
        # ------------------------------
        abnormal_flag = False
        reasons = []
        if any_big_cluster:
            abnormal_flag = True
            reasons.append(f"Cluster ≥ {CLUSTER_ALERT_SIZE}")
        if mean_nnd <= CONGESTION_NND_THRESH:
            abnormal_flag = True
            reasons.append("High congestion")
        if running_flag:
            abnormal_flag = True
            reasons.append("Fast movement detected")

        verdict_text = "ABNORMAL" if abnormal_flag else "NORMAL"
        alert_text = "True" if alert_flag else "False"

        # ------------------------------
        # DRAW RESULTS
        # ------------------------------
        # boxes + small cluster labels
        # compute cluster labels per detection for drawing
        for idx, box in enumerate(bboxes):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (16, 255, 16), 2)
            # draw cluster index if available
            if idx < len(labels):
                lab = labels[idx]
                txt = f"C{lab}" if lab != -1 else "C-"
                cv2.putText(frame, txt, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)

        # top-left info
        info = [
            f"Frame: {frame_idx}",
            f"Detections: {len(centroids)}",
            f"Mean NND: {mean_nnd:.1f}px",
            f"Mean Disp: {mean_disp:.1f}px",
            f"Unstable fraction: {unstable_fraction:.2f}",
            f"ALERT: {alert_text}"
        ]
        y0 = 20
        for i, s in enumerate(info):
            cv2.putText(frame, s, (8, y0 + i*18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # verdict overlay - show both ALERT and NORMAL/ABNORMAL
        cv2.rectangle(frame, (5, h-80), (w-5, h-5), (0,0,0), -1)
        # left side: VERDICT (NORMAL/ABNORMAL)
        color_v = (0, 200, 0) if not abnormal_flag else (0, 0, 255)
        cv2.putText(frame, f"VERDICT: {verdict_text}", (10, h-40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_v, 2)
        # right side: ALERT True/False
        color_a = (0, 0, 255) if alert_flag else (0, 200, 0)
        cv2.putText(frame, f"ALERT: {alert_text}", (w//2 + 10, h-40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_a, 2)

        # reasons below verdict
        for i, r in enumerate(reasons[:3]):
            cv2.putText(frame, "- " + r, (10, h-18 + i*16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        cv2.imshow("Crowd Proximity / ALERT Demo", frame)
        if writer:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="yolov8n.pt")
    p.add_argument("--source", type=str, default="0")
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    run_live(
        model_path=args.model,
        source=args.source,
        device=args.device,
        imgsz=args.imgsz,
        out_video=args.out
    )
