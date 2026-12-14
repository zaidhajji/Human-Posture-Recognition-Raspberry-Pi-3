import glob, json, os, random, collections
import cv2

DRY_RUN = False            # first run: only count candidates, then set to False
MAX_PER_CLASS = 1000
MIN_H = 100               # skip persons smaller than this (pixels)
PAD = 0.10                # margin around each person

IMG_DIR = "raw/images_extracted/JPEGImages"
FLAG_TO_CLASS = {"stand": "standing", "sit": "sitting", "lying": "lying", "bendover": "bending"}

random.seed(0)
files = glob.glob("raw/Annotations/*.json")
random.shuffle(files)

# collect candidates
cands = collections.defaultdict(list)       # class -> [(filename, person_index, bbox)]
for jf in files:
    d = json.load(open(jf))
    h = d["height"]
    for i, p in enumerate(d["persons"]):
        on = [k for k, v in p["actions"].items() if v == 1]
        if len(on) != 1 or on[0] not in FLAG_TO_CLASS:
            continue
        cls = FLAG_TO_CLASS[on[0]]
        b = p["bndbox"]
        x1, y1, x2, y2 = b["xmin"], b["ymin"], b["xmax"], b["ymax"]
        if y2 - y1 < MIN_H:
            continue
        if cls != "lying" and (y1 <= 2 or y2 >= h - 3):   # head or feet cut by the image edge
            continue
        cands[cls].append((d["filename"], i, (x1, y1, x2, y2)))

print("candidates per class:", {c: len(v) for c, v in cands.items()})

if not DRY_RUN:
    saved = collections.Counter()
    for cls, items in cands.items():
        os.makedirs(f"dataset/{cls}", exist_ok=True)
        for fn, i, (x1, y1, x2, y2) in items[:MAX_PER_CLASS]:
            img = cv2.imread(os.path.join(IMG_DIR, fn))
            if img is None:
                continue
            H, W = img.shape[:2]
            pw, ph = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
            crop = img[max(0, y1 - ph):min(H, y2 + ph), max(0, x1 - pw):min(W, x2 + pw)]
            if crop.size == 0:
                continue
            cv2.imwrite(f"dataset/{cls}/polar_{fn[:-4]}_{i}.jpg", crop)
            saved[cls] += 1
    print("images saved:", dict(saved))
