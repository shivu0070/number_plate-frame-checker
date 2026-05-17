from ultralytics import YOLO

# ---------------- CONFIG ----------------
DATA_YAML = "data_v2/data.yaml"
BASE_MODEL = "yolov8n.pt"   # start small, stable
DEVICE = 0
BATCH = 8
IMG_SIZE = 640
EPOCHS = 60
    # set to "cpu" if no GPU
# ---------------------------------------

def main():
    print("🔹 Loading base YOLO model...")
    model = YOLO(BASE_MODEL)

    print("🚀 Starting training...")
    model.train(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        epochs=EPOCHS,
        batch=BATCH,
        device=DEVICE,
        project="runs/detect",
        name="plate_frame_detector",
        exist_ok=True
    )

    print("\n🏁 Training complete")
    print("Best weights saved at:")
    print("runs/detect/plate_frame_detector/weights/best.pt")

if __name__ == "__main__":
    main()
