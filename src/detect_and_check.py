import os
import cv2
from ultralytics import YOLO

# ---------------- CONFIG ----------------
PLATE_MODEL_PATH = "models/plate_detector/license-plate-finetune-v1l.pt"
FRAME_MODEL_PATH = "models/frame_classifier/best.pt"
IMAGE_DIR = "data/test"

PLATE_CONF = 0.40
FRAME_CONF = 0.55

PAD_X = 0.25   # horizontal context
PAD_Y = 0.35   # vertical context
# ---------------------------------------

print("\n🔹 Loading models...")
plate_model = YOLO(PLATE_MODEL_PATH)
frame_model = YOLO(FRAME_MODEL_PATH)
print("✅ Models loaded\n")

for img_name in sorted(os.listdir(IMAGE_DIR)):
    if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(IMAGE_DIR, img_name)
    img = cv2.imread(img_path)

    if img is None:
        print(f"{img_name} → ❌ unreadable")
        continue

    H, W = img.shape[:2]
    plate_results = plate_model(img, verbose=False)

    plate_found = False

    for box in plate_results[0].boxes:
        if float(box.conf[0]) < PLATE_CONF:
            continue

        plate_found = True
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # -------- CONTEXT EXPANSION --------
        bw, bh = x2 - x1, y2 - y1
        px, py = int(bw * PAD_X), int(bh * PAD_Y)

        ex1 = max(0, x1 - px)
        ey1 = max(0, y1 - py)
        ex2 = min(W, x2 + px)
        ey2 = min(H, y2 + py)

        crop = img[ey1:ey2, ex1:ex2]
        if crop.size == 0:
            continue
        # ----------------------------------

        frame_results = frame_model(crop, verbose=False)

        if not frame_results or frame_results[0].boxes is None:
            print(f"{img_name} → ⚠️ frame model no detection")
            continue

        best = max(frame_results[0].boxes, key=lambda b: float(b.conf[0]))
        conf = float(best.conf[0])
        cls = int(best.cls[0])

        if conf < FRAME_CONF:
            print(f"{img_name} → ⚠️ LOW CONF FRAME ({conf:.2f})")
            continue

        if cls == 0:
            print(f"{img_name} → ✅ FRAME PRESENT ({conf:.2f})")
        else:
            print(f"{img_name} → ❌ NO FRAME ({conf:.2f})")

    if not plate_found:
        print(f"{img_name} → ⚠️ NO PLATE DETECTED")

print("\n🏁 DONE\n")
