# Plate Frame Checker

Detects vehicle license plates in images and checks whether the plate has a **decorative frame / holder** around it.

The pipeline chains two YOLO models:

1. **License plate detector** — locates the plate in the image.
2. **Frame classifier** — runs on a padded crop around the plate and decides whether a frame is present.

**Training curves:**

![Training results](training/results/results.png)

**Confusion matrix (normalized):**

![Confusion matrix](training/results/confusion_matrix_normalized.png)

**Validation batch — ground-truth labels:**

![Validation labels](training/results/val_batch0_labels.jpg)

**Validation batch — model predictions:**

![Validation predictions](training/results/val_batch0_pred.jpg)
## Models

| Model | Path | Source |
|-------|------|--------|
| License plate detector | `models/plate_detector/license-plate-finetune-v1l.pt` | Pre-trained model from Hugging Face (`license-plate-finetune-v1l`) |
| Frame classifier | `models/frame_classifier/best.pt` | **Trained in-house** — see [training/](training/) |

The frame classifier was trained from scratch by me on a hand-curated dataset of license plate crops (frame vs. no-frame). The plate detector is the off-the-shelf Hugging Face fine-tune used as-is.

## Project structure

```
plate-frame-checker/
├── data/
│   └── test/                       # Test images for inference
├── models/
│   ├── plate_detector/             # HF plate detector weights
│   └── frame_classifier/           # Self-trained frame classifier weights
├── src/
│   └── detect_and_check.py         # Main inference pipeline
├── training/                       # Training pipeline (see below)
│   ├── prepare_context_crops.py
│   ├── build_yolo_dataset.py
│   ├── train_yolo_frame_detector.py
│   ├── data.yaml
│   ├── sample_data/                # 10 + 10 example crops
│   └── results/                    # Training metrics + plots
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

> The pinned `torch==2.3.1+cu121` build requires the PyTorch CUDA 12.1 wheel index:
> ```bash
> pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 --index-url https://download.pytorch.org/whl/cu121
> ```
> For CPU-only, install plain `torch` / `torchvision` instead.

## Usage

Place test images in `data/test/` and run:

```bash
python src/detect_and_check.py
```

Output for each image:

- `✅ FRAME PRESENT (conf)` — plate found, frame detected
- `❌ NO FRAME (conf)` — plate found, no frame
- `⚠️ LOW CONF FRAME` — frame model below confidence threshold
- `⚠️ NO PLATE DETECTED` — plate detector found nothing

## Inference config

Tunable values in [src/detect_and_check.py](src/detect_and_check.py):

| Setting | Default | Description |
|---------|---------|-------------|
| `PLATE_CONF` | `0.40` | Min confidence for plate detection |
| `FRAME_CONF` | `0.55` | Min confidence for frame classification |
| `PAD_X` | `0.25` | Horizontal context padding around the plate crop |
| `PAD_Y` | `0.35` | Vertical context padding around the plate crop |

---

## Training (frame classifier)

The frame classifier is a **YOLOv8n** model fine-tuned on a custom dataset I built and labeled myself.

### Dataset

- **Source:** ~2,089 raw vehicle images collected manually.
- **Labeling:** Cropped around each plate with context padding (see `prepare_context_crops.py`), then sorted by hand into two folders — `frame/` and `no_frame/`.
- **Final labeled set:** 349 crops (169 `plate_with_frame`, 180 `plate_without_frame`), 80/20 train/val split.
- **What's in the repo:** [training/sample_data/](training/sample_data/) contains **10 examples per class** as a representative sample. The full raw and labeled set is **not committed** (size + cleanup after training).

### Pipeline

| Step | Script | Purpose |
|------|--------|---------|
| 1 | [training/prepare_context_crops.py](training/prepare_context_crops.py) | Run the HF plate detector on raw images, save padded plate crops (35% X / 60% Y context) |
| 2 | *(manual)* | Sort crops by hand into `labeled/frame/` and `labeled/no_frame/` |
| 3 | [training/build_yolo_dataset.py](training/build_yolo_dataset.py) | 80/20 train-val split, generate YOLO labels (full-image box per class) |
| 4 | [training/train_yolo_frame_detector.py](training/train_yolo_frame_detector.py) | Train YOLOv8n — 60 epochs, imgsz 640, batch 8 |

### Results

Final epoch (60) on validation set — full log in [training/results/results.csv](training/results/results.csv):

| Metric | Value |
|--------|-------|
| Precision | **0.943** |
| Recall | **0.931** |
| mAP@0.5 | **0.980** |
| mAP@0.5:0.95 | **0.978** |



### Reproducing the training

```bash
cd training
# 1. Drop raw vehicle images into data_v2/raw/
python prepare_context_crops.py
# 2. Manually sort data_v2/processed/context_crops into data_v2/labeled/frame and /no_frame
# 3. Build the YOLO-formatted dataset
python build_yolo_dataset.py
# 4. Train
python train_yolo_frame_detector.py
# Best weights → runs/detect/plate_frame_detector/weights/best.pt
```

---

## Notes

- Built and tested on Python 3.10 with CUDA 12.1.
- Model weight files are committed directly; if the repo grows further, switch to Git LFS.
