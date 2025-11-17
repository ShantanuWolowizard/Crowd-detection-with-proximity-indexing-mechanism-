import os
import json
import random
import cv2
import numpy as np
from collections import Counter, defaultdict, deque
from pycocotools.coco import COCO

# ========= PATHS =========
IMAGE_DIR = 'train2017'
INST_ANN_PATH = os.path.join('annotations', 'instances_train2017.json')
CAPT_ANN_PATH = os.path.join('annotations', 'captions_train2017.json')

OUTPUT_DIR = 'normal_dataset'
OUTPUT_IMG_DIR = os.path.join(OUTPUT_DIR, 'images')
OUTPUT_COCO_PATH = os.path.join(OUTPUT_DIR, 'annotations.json')     # COCO-compatible output
OUTPUT_META_PATH = os.path.join(OUTPUT_DIR, 'meta_normal.json')     # sidecar metadata (captions, mode, keywords)

# ========= CONFIG =========
MAX_PEOPLE = 4
TARGET_NEW_IMAGES = 10_000              # add exactly this many new images
BLOCK_SIZE = 100                        # switch modes every 100 *seen* images
CAPTION_KEEP_BASE_PROB = 0.65
CAPTION_RARITY_POWER = 1.0
PIXEL_PROX_THRESH = 150
DRAW_BOXES = True

# Robustness knobs
EPS = 0.15                              # min acceptance probability in caption mode
WINDOW = 1000                           # starvation window size (images seen)
MIN_ACCEPT_IN_WINDOW = 120              # if less than this accepted in WINDOW -> force random burst
FORCE_RANDOM_BURST = 200                # number of images to force random after starvation
RANDOM_MODE_BIAS = 1.0                  # in random mode, always attempt save (still respects people rule)

# Wraparound safety
MAX_FULL_PASSES = 3                     # max full passes over all_img_ids if we can't reach target

# ======== SETUP =========
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

# Load COCO instances & captions
coco_inst = COCO(INST_ANN_PATH)
coco_capt = COCO(CAPT_ANN_PATH)

person_cat_id = coco_inst.getCatIds(catNms=['person'])[0]
all_img_ids = coco_inst.getImgIds(catIds=[person_cat_id])

# ---- Build img_id -> captions (lowercased)
imgid_to_captions = defaultdict(list)
for ann in coco_capt.loadAnns(coco_capt.getAnnIds()):
    if 'image_id' in ann and 'caption' in ann:
        imgid_to_captions[ann['image_id']].append(ann['caption'].lower())

# ---- Diversification keywords
KEYWORDS = {
    'outdoor':  ['desert','beach','park','street','stadium','market','marketplace','forest','mountain','river','lake','beachfront','plaza','alley'],
    'indoor':   ['station','airport','office','classroom','kitchen','mall','store','supermarket','corridor','hallway','room','warehouse','gym'],
    'lighting': ['night','sunlight','sunny','bright','dark','shadow','shadows','evening','dawn','dusk','neon','lamplight'],
    'weather':  ['rain','snow','fog','foggy','storm','windy','cloudy','hail','drizzle'],
    'transit':  ['train','bus','platform','subway','tram','railway','terminal','tracks'],
    'nature':   ['sand','dune','ocean','sea','tree','trees','grass','field','meadow'],
    'sports':   ['soccer','football','basketball','baseball','tennis','cricket','stadium','court','pitch']
}
WORD_TO_CATEGORY = {w: cat for cat, words in KEYWORDS.items() for w in words}

# ---- In-memory counters (reset each run)
category_counts = Counter()             # used for rarity weighting during acceptance

# ========= RESUME / EXISTING FILES =========
processed_files = set(os.listdir(OUTPUT_IMG_DIR))
start_folder_count = len(processed_files)

# We still compute start_index for logging; wraparound will ignore it for termination
last_processed_img_id = None
if os.path.exists(OUTPUT_COCO_PATH):
    try:
        with open(OUTPUT_COCO_PATH, 'r') as f:
            existing_coco = json.load(f)
        if existing_coco.get('images'):
            last_processed_img_id = existing_coco['images'][-1]['id']
    except Exception:
        last_processed_img_id = None

start_index = 0
if last_processed_img_id is not None:
    try:
        idx = all_img_ids.index(last_processed_img_id)
        start_index = idx + 1
    except ValueError:
        start_index = 0

# ========= PREP COCO OUTPUT STRUCTURES =========
if os.path.exists(OUTPUT_COCO_PATH):
    with open(OUTPUT_COCO_PATH, 'r') as f:
        out_coco = json.load(f)
    next_ann_id = max([a['id'] for a in out_coco.get('annotations', [])] + [0]) + 1
else:
    out_coco = {
        'images': [],
        'annotations': [],
        'categories': coco_inst.loadCats([person_cat_id])  # keep only 'person'
    }
    next_ann_id = 1

# Sidecar meta for this run
meta_entries = []

# ========= UTILS =========
def compute_center(bbox):
    x, y, w, h = bbox
    return np.array([x + w/2.0, y + h/2.0], dtype=np.float32)

def get_distance_matrix(centers):
    if len(centers) == 0:
        return np.zeros((0,0), dtype=np.float32)
    diffs = centers[:, None, :] - centers[None, :, :]
    return np.sqrt((diffs ** 2).sum(axis=2))

def choose_mode(images_seen):
    # alternate every BLOCK_SIZE seen images
    block = (images_seen // BLOCK_SIZE) % 2
    return 'caption' if block == 0 else 'random'

def caption_categories_for_img(img_id):
    caps = imgid_to_captions.get(img_id, [])
    matched = set()
    for cap in caps:
        for word in WORD_TO_CATEGORY:
            if word in cap:
                matched.add(WORD_TO_CATEGORY[word])
    return list(matched), caps

def acceptance_prob_from_categories(cats):
    if not cats:
        return 0.0
    scores = []
    for c in cats:
        rarity = 1.0 / (category_counts[c] + 1.0)
        rarity = rarity ** CAPTION_RARITY_POWER
        scores.append(rarity)
    return CAPTION_KEEP_BASE_PROB * (sum(scores) / len(scores))

def process_image(img_id):
    """Return (saved: bool, meta: dict|None)."""
    global next_ann_id, skipped_existing, saved_new, processed_files

    img_info = coco_inst.loadImgs(img_id)[0]
    file_name = img_info['file_name']
    save_path = os.path.join(OUTPUT_IMG_DIR, file_name)

    if os.path.exists(save_path):
        skipped_existing += 1
        return False, None

    img_path = os.path.join(IMAGE_DIR, file_name)
    image = cv2.imread(img_path)
    if image is None:
        return False, None

    ann_ids = coco_inst.getAnnIds(imgIds=img_id, catIds=[person_cat_id])
    anns = coco_inst.loadAnns(ann_ids)
    if len(anns) == 0:
        return False, None

    if len(anns) <= MAX_PEOPLE:
        kept_anns = anns
    else:
        centers = np.array([compute_center(a['bbox']) for a in anns], dtype=np.float32)
        D = get_distance_matrix(centers)
        prox_counts = (D < PIXEL_PROX_THRESH).sum(axis=1)
        keep_idx = np.argsort(-prox_counts)[:MAX_PEOPLE]
        keep_set = set(int(i) for i in keep_idx)
        kept_anns = [anns[i] for i in keep_idx]
        # Black out others
        for i, ann in enumerate(anns):
            if i not in keep_set:
                x, y, w, h = map(int, ann['bbox'])
                x = max(0, x); y = max(0, y)
                x2 = min(image.shape[1], x + max(0, w))
                y2 = min(image.shape[0], y + max(0, h))
                image[y:y2, x:x2] = 0

    if DRAW_BOXES:
        for ann in kept_anns:
            x, y, w, h = map(int, ann['bbox'])
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imwrite(save_path, image)
    processed_files.add(file_name)
    saved_new += 1

    # COCO outputs
    out_coco['images'].append({
        'id': img_info['id'],
        'file_name': file_name,
        'height': img_info['height'],
        'width': img_info['width']
    })
    for ann in kept_anns:
        out_coco['annotations'].append({
            'id': next_ann_id,
            'image_id': img_info['id'],
            'category_id': ann['category_id'],
            'bbox': ann['bbox'],
            'area': ann['area'],
            'iscrowd': ann['iscrowd']
        })
        next_ann_id += 1

    return True, {'image_id': img_info['id'], 'file_name': file_name}

# ========= MAIN LOOP (with WRAPAROUND + SAFETY) =========
accepted = 0
images_seen = 0
skipped_existing = 0
saved_new = 0

i = start_index
mode_counts = Counter()
summary_category_counts = Counter()
recent_accepts = deque(maxlen=WINDOW)
force_random_until = -1

full_passes = 0
last_saved_at_i = -1

while accepted < TARGET_NEW_IMAGES:
    # wraparound
    if i >= len(all_img_ids):
        i = 0
        full_passes += 1
        # safety: if we've made a full pass with zero new saves, break
        if last_saved_at_i == -1 or saved_new == 0:
            # first pass with no saves yet → keep going
            pass
        else:
            # if no new saves happened during last full pass, stop
            if last_saved_at_i == saved_new:
                break
        last_saved_at_i = saved_new
        if full_passes >= MAX_FULL_PASSES:
            break

    img_id = all_img_ids[i]
    images_seen += 1

    # Pick mode (with starvation override)
    mode = choose_mode(images_seen)
    if i <= force_random_until:
        mode = 'random'

    if mode == 'caption':
        cats, caps = caption_categories_for_img(img_id)
        prob = max(EPS, acceptance_prob_from_categories(cats))

        if random.random() <= prob:
            saved, meta = process_image(img_id)
            recent_accepts.append(bool(saved))
            if saved:
                accepted += 1
                mode_counts['caption'] += 1
                for c in cats:
                    category_counts[c] += 1
                    summary_category_counts[c] += 1
                meta_entries.append({
                    'image_id': meta['image_id'],
                    'file_name': meta['file_name'],
                    'mode': 'caption',
                    'matched_categories': cats,
                    'captions': caps
                })
        else:
            recent_accepts.append(False)

        # starvation → force random burst
        if len(recent_accepts) == WINDOW and sum(recent_accepts) < MIN_ACCEPT_IN_WINDOW:
            force_random_until = i + FORCE_RANDOM_BURST

    else:
        cats, caps = caption_categories_for_img(img_id)
        if random.random() < RANDOM_MODE_BIAS:
            saved, meta = process_image(img_id)
            recent_accepts.append(bool(saved))
            if saved:
                accepted += 1
                mode_counts['random'] += 1
                for c in cats:
                    summary_category_counts[c] += 1
                meta_entries.append({
                    'image_id': meta['image_id'],
                    'file_name': meta['file_name'],
                    'mode': 'random',
                    'matched_categories': cats,
                    'captions': caps
                })
        else:
            recent_accepts.append(False)

    i += 1

# ========= SAVE OUTPUTS =========
with open(OUTPUT_COCO_PATH, 'w') as f:
    json.dump(out_coco, f)

if os.path.exists(OUTPUT_META_PATH):
    try:
        with open(OUTPUT_META_PATH, 'r') as f:
            old_meta = json.load(f)
    except Exception:
        old_meta = []
else:
    old_meta = []

with open(OUTPUT_META_PATH, 'w') as f:
    json.dump(old_meta + meta_entries, f)

# ========= END-OF-RUN SUMMARY =========
end_folder_count = len(os.listdir(OUTPUT_IMG_DIR))
total = accepted
print(f"\n✅ Done. Accepted new images this run: {accepted} (target {TARGET_NEW_IMAGES}).")
print(f"   Output dir: {OUTPUT_DIR}")
print("\n--- Mode distribution (this run) ---")
for k in ['caption','random']:
    v = mode_counts.get(k, 0)
    pct = (v/total*100) if total > 0 else 0.0
    print(f"{k:>8}: {v:6d}  ({pct:5.1f}%)")

if total > 0:
    print("\n--- Category diversity (this run) ---")
    for cat, cnt in summary_category_counts.most_common():
        pct = cnt / total * 100.0
        print(f"{cat:>10}: {cnt:6d}  ({pct:5.1f}%)")
    zero_cats = [c for c in KEYWORDS.keys() if c not in summary_category_counts]
    if zero_cats:
        print("\n(no matches this run for):", ", ".join(zero_cats))
else:
    print("\n(no images accepted this run)")

print("\n--- Throughput summary ---")
print(f"images_seen:       {images_seen}")
print(f"skipped_existing:  {skipped_existing}")
print(f"saved_new:         {saved_new}")
print(f"folder_count:      start={start_folder_count} -> end={end_folder_count} "
      f"(delta={end_folder_count - start_folder_count})")

if accepted < TARGET_NEW_IMAGES:
    print("\n⚠️  Stopped early: likely ran out of unseen images in COCO or hit safety limit.")
    print("   If you truly want more, consider:")
    print("   - Confirm train2017 is fully downloaded and accessible.")
    print("   - Increase MAX_FULL_PASSES or add more sources (val2017, external datasets).")
    print("   - Remove DRAW_BOXES if IO is a bottleneck, or relax caption acceptance knobs.\n")
