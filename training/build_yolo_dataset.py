import os
import random
import shutil

# ---------------- CONFIG ----------------
BASE_DIR = "data_v2"
LABELED_DIR = os.path.join(BASE_DIR, "labeled")
YOLO_DIR = os.path.join(BASE_DIR, "yolo_dataset")

TRAIN_RATIO = 0.8
RANDOM_SEED = 42

CLASS_MAP = {
    "frame": 0,      # plate_with_frame
    "no_frame": 1    # plate_without_frame
}
# ---------------------------------------

random.seed(RANDOM_SEED)

# Create folders
for split in ["train", "val"]:
    os.makedirs(os.path.join(YOLO_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(YOLO_DIR, "labels", split), exist_ok=True)

def process_class(class_name):
    class_id = CLASS_MAP[class_name]
    src_dir = os.path.join(LABELED_DIR, class_name)

    images = [
        f for f in os.listdir(src_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    split_idx = int(len(images) * TRAIN_RATIO)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    for split, img_list in [("train", train_imgs), ("val", val_imgs)]:
        for img in img_list:
            src_img = os.path.join(src_dir, img)
            dst_img = os.path.join(YOLO_DIR, "images", split, img)

            shutil.copy2(src_img, dst_img)

            label_name = os.path.splitext(img)[0] + ".txt"
            label_path = os.path.join(YOLO_DIR, "labels", split, label_name)

            # YOLO format: class x_center y_center width height
            # Full image box (normalized)
            with open(label_path, "w") as f:
                f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")

    return len(train_imgs), len(val_imgs)

print("🔹 Building YOLO dataset...\n")

total = {}
for cls in CLASS_MAP:
    tr, va = process_class(cls)
    total[cls] = (tr, va)
    print(f"{cls}: train={tr}, val={va}")

print("\n🏁 DONE")
print("Dataset created at:", YOLO_DIR)
