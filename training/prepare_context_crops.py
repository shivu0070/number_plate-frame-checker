import os
import cv2
from ultralytics import YOLO

# ---------------- CONFIG ----------------
RAW_DIR = "data_v2/raw"
OUT_DIR = "data_v2/processed/context_crops"
LOG_DIR = "data_v2/logs"

PLATE_MODEL_PATH = "../models/plate_detector/license-plate-finetune-v1l.pt"

PAD_X = 0.35   # horizontal context
PAD_Y = 0.60   # vertical context
CONF_THRESH = 0.40
IMG_SIZE = 640
# ---------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

print("🔹 Loading plate detector...")
model = YOLO(PLATE_MODEL_PATH)
print("✅ Model loaded")

log_path = os.path.join(LOG_DIR, "skipped_images.txt")
log_file = open(log_path, "w")

count = 0
skipped = 0

files = sorted([
    f for f in os.listdir(RAW_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

for idx, fname in enumerate(files, start=1):
    src_path = os.path.join(RAW_DIR, fname)
    img = cv2.imread(src_path)

    if img is None:
        log_file.write(f"{fname} : unreadable\n")
        skipped += 1
        continue

    H, W = img.shape[:2]

    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    results = model(resized, verbose=False)

    if not results or results[0].boxes is None:
        log_file.write(f"{fname} : no plate detected\n")
        skipped += 1
        continue

    # take highest-confidence plate
    boxes = results[0].boxes
    best_box = None
    best_conf = 0

    for b in boxes:
        if float(b.conf) > best_conf:
            best_conf = float(b.conf)
            best_box = b

    if best_box is None or best_conf < CONF_THRESH:
        log_file.write(f"{fname} : low confidence\n")
        skipped += 1
        continue

    # YOLO coords → original image scale
    x1, y1, x2, y2 = best_box.xyxy[0].tolist()

    sx = W / IMG_SIZE
    sy = H / IMG_SIZE

    x1 = int(x1 * sx)
    x2 = int(x2 * sx)
    y1 = int(y1 * sy)
    y2 = int(y2 * sy)

    bw = x2 - x1
    bh = y2 - y1

    px = int(bw * PAD_X)
    py = int(bh * PAD_Y)

    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(W, x2 + px)
    cy2 = min(H, y2 + py)

    crop = img[cy1:cy2, cx1:cx2]

    if crop.size == 0:
        log_file.write(f"{fname} : empty crop\n")
        skipped += 1
        continue

    out_name = f"plate_ctx_{count:05d}.jpg"
    out_path = os.path.join(OUT_DIR, out_name)

    cv2.imwrite(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

    count += 1
    if count % 50 == 0:
        print(f"✔ Saved {count} crops")

log_file.close()

print("\n🏁 DONE")
print(f"✔ Context crops saved: {count}")
print(f"⚠ Skipped images: {skipped}")
print(f"📄 Skip log: {log_path}")
