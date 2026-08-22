# Morphology-Aware Industrial Crack Inspection System — Full Implementation Plan

## Context

**Hackathon**: India Computer Vision Hackathon 2026 (RVCE)
**Problem Statement #3**: INDUSTRIAL CRACK INSPECTION SYSTEM — Detect, classify, and count cracks and scratches on finished material surfaces in an industrial setting.
**Team**: Strawhat Pirates (5 members — Faizan, Pulkit, Chethan, Rahul, Akash)
**Paper**: [Defect Detection Paper Research.docx](file:///c:/Users/mmddf/Desktop/RVCE/Defect%20Detection%20Paper%20Research.docx) — "Morphology-Aware Steel Surface Defect Detection Using Multi-Scale Shape Feature Fusion and Deep Learning" (98.2% accuracy on NEU-CLS, dual-branch EfficientNet-B0 + morphological feature encoder + cross-attention fusion)

> [!IMPORTANT]
> **Strategy Decision**: We align with the submitted approach document (optical physics + DSP + Edge AI) AND extend it with the paper's **morphology-aware fusion** — giving us YOLO detection + DSP preprocessing + morphological explainability. This combination is our competitive edge: the approach doc describes the engineering, the morphology fusion provides the novel AI research angle.

---

## Decisions (All Locked ✅)

| Question               | Decision                                                                                                             |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Target material**    | Hot-rolled steel (finished material) — confirmed                                                                     |
| **GPU**                | Local RTX 4050 (6 GB VRAM) — batch size 8, YOLOv10m                                                                  |
| **Detector**           | **YOLOv10** (matches approach doc) + morphology fusion (paper's innovation)                                          |
| **Dataset**            | NEU-DET (1,800 imgs, 6 classes) + **Severstal from Kaggle** (~3,000 defect imgs) = **~5,000 total training images**  |
| **Preprocessing**      | **DSP pipeline** (FIR/IIR spatial filters + matrix normalization) + CLAHE + morphology attention maps                |
| **Real-time approach** | **Async two-pass** — YOLO at 60 FPS (main thread) + morphology fusion in background thread every 5th frame           |
| **Deployment**         | Laptop demo — **TensorRT** optimized (approach doc) + ONNX fallback                                                  |
| **Demo samples**       | **DIY steel samples** (buy + scratch, ₹200) or **phone screen display** of dataset images. Paper printouts as backup |
| **MCU for reject**     | Arduino Uno / ESP32 — prototyping the PLC reject interface (approach doc targets Siemens PLC + ModbusTCP)            |
| **Dashboard**          | FastAPI REST API → Akash's dashboard                                                                                 |

---

## Proposed Changes

### Project Structure

```
RVCE/
├── data/
│   ├── NEU-DET/                    # Raw NEU-DET dataset (downloaded)
│   │   ├── IMAGES/                 # 1,800 images (200x200 grayscale)
│   │   └── ANNOTATIONS/           # XML bounding-box annotations
│   ├── Severstal/                   # [NEW] Severstal Kaggle dataset
│   │   ├── train_images/           # ~12,568 images (256x1600 strips)
│   │   └── train.csv               # RLE-encoded defect masks
│   ├── processed/                  # After preprocessing + format conversion
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── labels/                 # YOLO-format .txt labels
│   │       ├── train/
│   │       ├── val/
│   │       └── test/
│   ├── real_samples/               # [NEW] Real steel sample images from your webcam
│   │   ├── images/                 # Captured images of real metal pieces
│   │   └── labels/                 # Quick annotations via LabelImg/Roboflow
│   └── dataset.yaml               # YOLO dataset config
│
├── morphology/                     # Branch B — Morphological Feature Encoder
│   ├── __init__.py
│   ├── preprocessing.py            # CLAHE + Gaussian filtering (Sec 3.2)
│   ├── dsp_filters.py              # [NEW] DSP spatial filters (FIR/IIR + matrix normalization)
│   ├── feature_extractor.py        # 10 morphological descriptors (Sec 3.3)
│   ├── attention_map.py            # EDT-based Morphology Attention Map (Sec 3.4)
│   └── encoder.py                  # MLP encoder: 10-dim → 64 → 128 embedding
│
├── models/
│   ├── __init__.py
│   ├── yolo_backbone.py            # YOLOv10 detection backbone (Branch A)
│   ├── cross_attention.py          # Transformer Cross-Attention Fusion (Sec 3.6)
│   ├── morphology_yolo.py          # Full integrated model: YOLO + morphology fusion
│   └── classification_head.py      # Morphology-refined classifier per detected ROI
│
├── hardware/                        # [NEW] MCU integration for reject mechanism
│   ├── arduino_reject.ino           # Arduino/ESP32 sketch: serial → servo/LED/buzzer
│   ├── serial_bridge.py             # Python serial comm: laptop → MCU
│   └── wiring_diagram.md            # Pin connections + circuit schematic
│
├── training/
│   ├── ... (as listed below)
│
│   # NOTE: Real-time architecture uses async two-pass design:
│   #   Main thread:       webcam → YOLOv10n detect → bboxes + initial class → display + Arduino serial
│   #   Background thread: every 5th frame → morphology features → cross-attention → refined class + SHAP → dashboard
│   ├── train_yolo_baseline.py      # Stage 1: Train vanilla YOLOv10 for detection
│   ├── train_morphology_fusion.py  # Stage 2: Add fusion head, fine-tune
│   ├── train_paper_classifier.py   # Ablation: Reproduce paper's classification results
│   ├── finetune_real_samples.py    # [NEW] Fine-tune on real steel sample images
│   ├── augmentation.py             # Albumentations pipeline (paper's augmentations + extras)
│   ├── losses.py                   # Joint loss: YOLO loss + CCE + morphology consistency
│   └── config.yaml                 # All hyperparameters
│
├── evaluation/
│   ├── evaluate.py                 # mAP, precision, recall, F1 per class
│   ├── robustness_test.py          # Degrade test set (blur, noise, low-light), measure drop
│   ├── explainability.py           # Grad-CAM + SHAP on morphology features
│   ├── count_defects.py            # Per-image defect counting + pass/fail logic
│   └── ablation.py                 # Reproduce Table 4 ablation study
│
├── inference/
│   ├── detect.py                   # Single-image inference pipeline
│   ├── batch_detect.py             # Batch/folder inference
│   ├── realtime.py                 # Camera/video stream inference loop
│   ├── export_model.py             # Export to ONNX + TensorRT (approach doc alignment)
│   └── api_server.py               # FastAPI server for dashboard integration
│
├── dashboard/                       # Akash's QC dashboard (separate)
│   └── README.md
│
├── docs/
│   ├── design_approach.md          # Hackathon submission: design document
│   ├── test_plan.md                # Hackathon submission: test cases
│   ├── installation.md             # Hackathon submission: setup instructions
│   └── presentation/               # Pitch deck assets
│
├── scripts/
│   ├── download_neu_det.py         # Download + extract NEU-DET dataset
│   ├── download_severstal.py       # [NEW] Download Severstal + convert RLE masks → YOLO bboxes
│   ├── convert_annotations.py      # VOC XML → YOLO .txt format
│   ├── split_dataset.py            # 70/15/15 stratified split
│   └── visualize_predictions.py    # Draw bboxes + labels on images
│
├── tests/
│   ├── test_morphology.py          # Unit tests for morphological feature extraction
│   ├── test_attention_map.py       # Unit tests for EDT attention generation
│   ├── test_fusion.py              # Unit tests for cross-attention module
│   └── test_pipeline.py            # Integration test: image → detection → count
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

### Phase 1: Environment & Data Pipeline (Days 1–3)

#### [NEW] `requirements.txt`

```
torch>=2.0
torchvision
ultralytics>=8.2
opencv-python-headless
scikit-image
scipy
albumentations>=1.4
numpy
matplotlib
seaborn
PyYAML
fastapi
uvicorn
shap
grad-cam
openpyxl
```

#### [NEW] `scripts/download_neu_det.py`

- Downloads NEU-DET from the official source (Northeastern University / Kaggle mirror)
- Extracts to `data/NEU-DET/`
- Validates file counts: 1,800 images, 1,800 XML annotations

#### [NEW] `scripts/download_severstal.py`

- Downloads Severstal Steel Defect Detection dataset from Kaggle (`severstal-steel-defect-detection`)
- Decodes RLE (Run-Length Encoded) masks → binary masks → bounding boxes via `cv2.findContours` + `cv2.boundingRect`
- Maps Severstal classes to NEU-DET classes:
  - Severstal Class 1 → `patches` / `inclusion`
  - Severstal Class 2 → `scratches` / `rolled_in_scale`
  - Severstal Class 3 → `crazing`
  - Severstal Class 4 → `pitted_surface`
- Crops 256×1600 strip images into 200×200 patches centered on defects
- Filters out defect-free images (only ~6,000 of 12,568 have defects)
- Outputs YOLO-format labels to `data/processed/labels/`
- **Result**: ~3,000 additional usable defect images merged with NEU-DET

#### [NEW] `scripts/convert_annotations.py`

- Parses VOC-format XML annotations (`<bndbox>` with `xmin, ymin, xmax, ymax`)
- Converts to YOLO format: `class_id x_center y_center width height` (all normalized 0–1)
- Maps 6 classes: `{0: crazing, 1: inclusion, 2: patches, 3: pitted_surface, 4: rolled_in_scale, 5: scratches}`
- Outputs to `data/processed/labels/`

#### [NEW] `scripts/split_dataset.py`

- 70/15/15 stratified split (same ratio as paper, Section 4.2)
- Ensures each class has proportional representation in train/val/test
- Copies images and labels to respective `train/`, `val/`, `test/` directories
- Generates `data/dataset.yaml` for Ultralytics YOLO

#### [NEW] `data/dataset.yaml`

```yaml
path: ../data/processed
train: images/train
val: images/val
test: images/test
nc: 6
names:
  [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled_in_scale",
    "scratches",
  ]
```

---

### Phase 2: Morphological Feature Encoder — Branch B (Days 3–6)

> This is the paper's core novel contribution. We reuse the architecture **exactly** as specified in Sections 3.3–3.4, then adapt it to work with detected ROIs instead of full images.

#### [NEW] `morphology/preprocessing.py`

- **CLAHE** (Contrast Limited Adaptive Histogram Equalization): `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))`
- **Gaussian smoothing**: `cv2.GaussianBlur(img, (5,5), σ=1.0)` — paper's Section 3.2
- Applied identically at train and inference time (deterministic, no randomness)

#### [NEW] `morphology/feature_extractor.py`

Extracts the **10 morphological descriptors** from a binary defect mask (paper's Section 3.3):

| #    | Descriptor            | Method                                            | Paper Equation         |
| ---- | --------------------- | ------------------------------------------------- | ---------------------- |
| 1    | Area                  | `cv2.contourArea(contour)`                        | Zeroth spatial moment  |
| 2    | Perimeter             | `cv2.arcLength(contour, closed=True)`             | Arc length of boundary |
| 3    | Aspect Ratio          | `w_bb / h_bb` from `cv2.boundingRect`             | Eq. in Sec 3.3         |
| 4    | Circularity           | `4π·Area / Perimeter²`                            | Eq. in Sec 3.3         |
| 5    | Solidity              | `Area / cv2.contourArea(convexHull)`              | Eq. in Sec 3.3         |
| 6    | Convex Hull Perimeter | `cv2.arcLength(convexHull)`                       | Sec 3.3                |
| 7    | Compactness           | `Area / (π·(majorAxis/2)²)`                       | Eq. in Sec 3.3         |
| 8    | Eccentricity          | From eigenvalues of covariance matrix             | Eq. in Sec 3.3         |
| 9    | Edge Density          | `sum(edgePixels) / totalPixels` on Canny output   | Eq. in Sec 3.3         |
| 10   | Skeleton/Orientation  | `skimage.morphology.skeletonize` → angle variance | Sec 3.3                |
| 11\* | Texture Roughness     | RMS deviation of intensity from local mean        | Eq. in Sec 3.3         |

\*Paper lists 10 but defines 11 — we include all.

**Key implementation detail**: During **training**, we compute features from ground-truth bounding box ROIs. During **inference**, we compute features from YOLO's predicted bounding box ROIs. This is the architectural bridge between the paper (which assumes pre-cropped defects) and our detection pipeline.

#### [NEW] `morphology/attention_map.py`

- **Euclidean Distance Transform (EDT)**: `scipy.ndimage.distance_transform_edt(binary_mask)`
- **Gaussian decay**: `M(x,y) = exp(-D(x,y)² / (2·τ²))` — paper's Eq. in Section 3.4
- Temperature parameter `τ` controls attention bandwidth (hyperparameter)
- Output: single-channel attention map, same spatial dims as input image
- Concatenated as 2nd channel to grayscale image before entering backbone

#### [NEW] `morphology/encoder.py`

- Input: 11-dimensional normalized feature vector
- Architecture: `Linear(11, 64) → ReLU → Dropout(0.2) → Linear(64, 128) → LayerNorm`
- Output: 128-dim morphological embedding `f_morph`
- This MLP is trained end-to-end with the full model

---

### Phase 3: Detection Backbone — Branch A Modified (Days 5–8)

#### [NEW] `models/yolo_backbone.py`

- Uses Ultralytics **YOLOv10n** or **YOLOv10s** as the detection backbone (matches approach doc)
- **YOLOv10 advantages over v8**: NMS-free detection (end-to-end), consistent dual assignments, lower latency
- **Modification from paper**: Paper uses EfficientNet-B0 for classification only. We replace it with YOLO for detection (localization + classification)
- Input: 2-channel tensor `[DSP_preprocessed_image, morphology_attention_map]`
  - Requires modifying YOLO's first conv layer from 3-channel → 2-channel (grayscale + attention map)
  - `model.model[0].conv = nn.Conv2d(2, 32, 3, 2, 1)` — reinitialize first layer
- Output: bounding boxes + class predictions + intermediate feature maps for fusion

#### [NEW] `models/cross_attention.py`

Implements the **Transformer Cross-Attention Fusion Module** (paper's Section 3.6):

```
Query  = W_Q · f_visual    (YOLO's RoI-pooled features for each detection)
Key    = W_K · f_morph      (morphological embedding from Branch B)
Value  = W_V · f_morph      (same morphological embedding)

Attention = softmax(Q · K^T / √d_k) · V
```

- `f_visual`: For each detected bounding box, RoI-pool from YOLO's intermediate feature map → flatten to sequence of visual tokens
- `f_morph`: 128-dim embedding from morphology encoder (computed per detected ROI)
- Multi-head attention with `num_heads=4`, `d_model=128`
- Output: fused embedding per detection, concatenated with original visual tokens → LayerNorm

#### [NEW] `models/classification_head.py`

- Takes fused embedding → `Linear(256, 128) → ReLU → Dropout(0.3) → Linear(128, 6) → Softmax`
- Re-scores/refines YOLO's class prediction using morphology-informed features
- During training, supervised by ground-truth class labels
- During inference, overrides YOLO's raw class prediction with morphology-refined prediction

#### [NEW] `models/morphology_yolo.py`

Full integrated pipeline:

1. **Preprocess** input image (CLAHE + Gaussian)
2. **Generate attention map** (EDT on edge-detected image)
3. **Run YOLO** on `[image, attention_map]` → get detections (bboxes + raw classes)
4. **For each detection**: crop ROI → extract morphology features → encode → get `f_morph`
5. **For each detection**: extract YOLO intermediate features for that ROI → get `f_visual`
6. **Cross-attention fusion** → refined class prediction
7. **Output**: list of `{bbox, class, confidence, morphology_features}` per image

---

### Phase 4: Training Pipeline (Days 7–12)

#### [NEW] `training/augmentation.py`

Paper's augmentations (Section 4.3) + industrial-relevant additions:

| Augmentation         | Paper?   | Parameters                                      |
| -------------------- | -------- | ----------------------------------------------- |
| Random Rotation      | ✅       | ±30°                                            |
| Horizontal Flip      | ✅       | p=0.5                                           |
| Vertical Flip        | ✅       | p=0.5                                           |
| Gaussian Noise       | ✅       | σ=0.02                                          |
| Brightness/Contrast  | ✅       | ±20%                                            |
| Random Crop + Resize | ✅       | 80-100% scale → resize to 200×200               |
| **Motion Blur**      | ❌ (new) | kernel 5-15, simulates conveyor motion          |
| **CLAHE variation**  | ❌ (new) | clip limit 1.5-3.0, robustness to preprocessing |

Uses Albumentations library with bounding-box-aware transforms (ensures labels transform with images).

#### [NEW] `training/losses.py`

Joint loss function (paper's Section 3.7):

```
L_total = L_yolo + α·L_cce + λ·L_morph
```

- `L_yolo`: Standard YOLO detection loss (box regression + objectness + class). Handled by Ultralytics internally.
- `L_cce`: Categorical Cross-Entropy on the morphology-refined classification head output.
- `L_morph`: Morphology-consistency regularization — ensures the morphological embedding stays close to its deterministic prior (prevents the MLP from drifting away from physical meaning).
- `α = 0.5`, `λ = 0.1` — initial values, tuned empirically.

#### [NEW] `training/config.yaml`

```yaml
# Matches paper's Section 4.4
optimizer: AdamW
learning_rate: 1e-4
lr_scheduler: CosineAnnealing
batch_size: 32
epochs: 100
weight_decay: 1e-4
image_size: 640 # YOLO standard (upscaled from 200x200)
morphology_tau: 10.0 # Attention map temperature
fusion_heads: 4 # Cross-attention heads
fusion_dim: 128 # Embedding dimension
alpha: 0.5 # CCE loss weight
lambda_morph: 0.1 # Morphology consistency weight
```

#### [NEW] `training/train_yolo_baseline.py`

**Stage 1** — Train vanilla YOLOv10 detector (no morphology):

- Purpose: Establish detection baseline (mAP@0.5) and get a working detector before adding complexity
- ~50 epochs, standard YOLO training via Ultralytics API
- Saves best weights to `runs/baseline/`

#### [NEW] `training/train_morphology_fusion.py`

**Stage 2** — Add morphology fusion, fine-tune:

- Loads Stage 1 YOLOv10 weights (frozen or partially frozen backbone)
- Adds Branch B (morphology encoder) + Cross-Attention Fusion + Classification Head
- Trains end-to-end with joint loss
- ~100 epochs (paper's setting)
- Saves best weights to `runs/morphology_fusion/`

#### [NEW] `training/train_paper_classifier.py`

**Ablation/Validation** — Reproduce paper's classification-only results:

- Uses NEU-CLS (pre-cropped, no detection needed)
- Dual-branch: EfficientNet-B0 + morphology encoder + cross-attention
- Target: 98.2% accuracy (paper's reported result)
- Validates that our morphology implementation is correct before using it in the detection pipeline

---

### Phase 5: Evaluation & Explainability (Days 12–16)

#### [NEW] `evaluation/evaluate.py`

Computes all metrics from the paper (Section 4.5):

- Per-class: Precision, Recall, F1-Score (reproduce Table 3)
- Overall: Accuracy, mAP@0.5, mAP@0.5:0.95, ROC-AUC
- Confusion matrix visualization
- Comparison table: vanilla YOLO vs YOLO + concat vs YOLO + cross-attention (reproduce Table 4 ablation)

#### [NEW] `evaluation/robustness_test.py`

Simulates industrial degradation (paper's Section 5.4):

- **Gaussian blur**: kernel sizes 3, 5, 7, 9 — simulates conveyor motion
- **Gaussian noise**: σ = 0.01, 0.03, 0.05 — simulates sensor noise
- **Illumination reduction**: brightness × 0.4, 0.6, 0.8 — simulates poor lighting
- Measures accuracy drop under each condition
- Target: <5% drop (paper reports 3.9% for their model vs 18.4% for ResNet50)

#### [NEW] `evaluation/explainability.py`

- **Grad-CAM**: Extract from YOLO's last conv layer — visualize what the network attends to
- **Morphology Heatmaps**: Overlay EDT attention maps on original images
- **SHAP analysis**: Compute SHAP values on the 11-dim morphology vector per detection
  - Shows which physical descriptors drove each classification decision
  - Example output: "Scratches flagged due to Aspect Ratio=0.87, Eccentricity=0.92"
- Generates publication-quality figures for the paper and pitch deck

#### [NEW] `evaluation/count_defects.py`

Hackathon-specific requirement — **defect counting**:

- For each input image/frame: run detection → NMS-filtered boxes → count per class
- Output: `{image_id, total_defects, per_class_counts: {crazing: N, scratches: M, ...}, pass_fail}`
- Pass/fail threshold: configurable rules (e.g., any crack → reject; >3 scratches → flag)
- Logs to JSON / SQLite for dashboard consumption

#### [NEW] `evaluation/ablation.py`

Systematic ablation study (reproduce paper's Table 4):

| Configuration                                    | Expected Accuracy |
| ------------------------------------------------ | ----------------- |
| YOLO baseline (no morphology)                    | ~95-96%           |
| YOLO + DSP preprocessing only                    | ~95.5-96.5%       |
| YOLO + morphology features (naive concat)        | ~96-97%           |
| YOLO + morphology attention map only             | ~96-97%           |
| YOLO + morphology + cross-attention (full model) | ~97-98%           |

---

### Phase 6: Inference & Deployment (Days 14–18)

#### [NEW] `inference/detect.py`

Single-image inference:

```python
python inference/detect.py --image path/to/image.png --weights runs/morphology_fusion/best.pt --conf 0.5
```

- Outputs: annotated image with bboxes + class labels + confidence + defect count
- Prints morphology features per detection for explainability

#### [NEW] `inference/batch_detect.py`

Folder/batch inference:

- Processes all images in a directory
- Outputs CSV summary: `image, defect_class, count, confidence, bbox_coords, morphology_features`
- Generates annotated output images

#### [NEW] `inference/realtime.py`

Camera/video stream inference loop:

- OpenCV VideoCapture (webcam, IP camera, or video file)
- Frame-by-frame detection → display annotated frames
- FPS counter + defect running tally
- For hackathon demo: can use a webcam + printed defect samples

#### [NEW] `inference/export_model.py`

Model export:

- PyTorch → ONNX (portable, runs anywhere)
- ONNX → **TensorRT** (NVIDIA GPU optimization, matches approach doc — target sub-10ms inference)
- Validates exported model produces identical outputs
- Benchmarks inference latency: PyTorch vs ONNX vs TensorRT

#### [NEW] `inference/api_server.py`

FastAPI REST server for dashboard integration:

```
POST /detect  → accepts image, returns JSON {detections, counts, pass_fail}
GET  /health  → server status
GET  /stats   → cumulative defect statistics
```

- Akash's dashboard calls this API

---

### Phase 7: Testing & Documentation (Days 16–21)

#### [NEW] `tests/test_morphology.py`

Unit tests for Branch B:

- Test each of the 11 morphological descriptors against known geometric shapes (circle → circularity≈1.0, rectangle → aspect ratio = w/h)
- Test CLAHE + Gaussian preprocessing produces expected output ranges
- Test MLP encoder output dimensions

#### [NEW] `tests/test_attention_map.py`

- Test EDT produces correct distance values for known binary masks
- Test Gaussian decay attention map has correct spatial properties (peak at defect, decay outward)
- Test attention map concatenation produces correct 2-channel tensor

#### [NEW] `tests/test_fusion.py`

- Test cross-attention dimensions: Q from visual, K/V from morphology, output correct shape
- Test end-to-end forward pass through full model (no NaN, correct output shape)

#### [NEW] `tests/test_pipeline.py`

Integration test:

- Load sample image → preprocess → detect → morphology extract → fuse → classify → count
- Verify output format matches API contract

#### [NEW] `docs/design_approach.md`

Hackathon submission document covering:

- Problem understanding & enrichment
- Architecture overview (dual-branch + fusion diagram)
- Dataset selection rationale
- Innovation: morphology-guided detection (paper's contribution extended to detection)
- Scalability & deployment path

#### [NEW] `docs/test_plan.md`

- Unit test cases for each module
- Integration test scenarios
- Robustness test matrix (blur × noise × illumination)
- Edge cases: no defects, overlapping defects, partial defects at image border

#### [NEW] `docs/installation.md`

- Environment setup (Python 3.10+, CUDA, requirements.txt)
- Dataset download instructions
- Training reproduction steps
- Inference quick-start

---

## Hackathon Demo Setup

### Hardware BOM (Bill of Materials)

| Component                  | Purpose                                                           | Est. Cost             | Owner  |
| -------------------------- | ----------------------------------------------------------------- | --------------------- | ------ |
| Laptop (RTX 4050)          | Training + live inference                                         | ✅ Have               | Faizan |
| USB webcam (720p+)         | Capture defect images live                                        | ₹500–1,500            | Pulkit |
| Webcam tripod/stand        | Fixed overhead mount                                              | ₹300–500              | Pulkit |
| Arduino Uno / ESP32        | Reject mechanism controller                                       | ₹400–600              | Pulkit |
| SG90 Servo motor           | Simulates reject arm push                                         | ₹80–150               | Pulkit |
| Red + Green LEDs           | Pass/Fail visual indicators                                       | ₹10                   | Pulkit |
| Buzzer                     | Audio alert on defect                                             | ₹20                   | Pulkit |
| Breadboard + jumpers       | Wiring                                                            | ₹100                  | Pulkit |
| Desk lamp / LED strip      | Controlled lighting on samples                                    | ₹200–500              | Pulkit |
| USB cable (Arduino)        | Serial comm laptop → MCU                                          | ✅ Comes with Arduino | Pulkit |
| **Real steel samples**     | Primary demo material — scrap metal with scratches/cracks/pitting | Free (scrap)          | All    |
| **Printed NEU-DET images** | Backup demo material                                              | ₹50                   | Akash  |
| **Total**                  |                                                                   | **₹1,600–3,400**      |        |

### Demo Material Options (Pick What Works for You)

> [!IMPORTANT]
> **You don't need real steel from a factory.** Any of these options work for the demo.

| Option                           | What                                                                 | Cost | Effort | Impressiveness |
| -------------------------------- | -------------------------------------------------------------------- | ---- | ------ | -------------- |
| **A. DIY samples** (recommended) | Buy cheap steel bars from hardware store, scratch/dent them yourself | ₹200 | 1 hour | ⭐⭐⭐⭐⭐     |
| **B. Phone/tablet screen**       | Display NEU-DET images on phone, point webcam at screen              | ₹0   | 5 min  | ⭐⭐⭐         |
| **C. Paper printouts**           | Print defect images on photo paper, slide under camera               | ₹100 | 30 min | ⭐⭐⭐         |
| **D. Pre-recorded video**        | Play a video of defective surfaces, run inference on it              | ₹0   | 10 min | ⭐⭐           |

**DIY sample recipe (Option A):**

- Buy 3-4 steel flat bars from any hardware store / SP Road (~₹50-100)
- Scratch with nail/screwdriver → **scratches**
- Hit edge with hammer → **cracks**
- Drop lemon juice/acid, wait 2 hrs → **pitting**
- Leave one clean → **pass** sample

### Domain Adaptation: Bridging NEU-DET → Real Samples

> [!WARNING]
> The model trains on NEU-DET images (factory camera, controlled lighting, 200×200). Your real demo uses a webcam + desk lamp on actual metal. There **will** be a domain gap.

**Fix (1-2 hours of work, before hackathon day):**

1. Set up your final webcam + lighting rig at home
2. Capture **50-100 images** of your real steel samples under that exact setup
3. Quick-annotate bounding boxes using [LabelImg](https://github.com/HumanSignal/labelImg) or [Roboflow](https://roboflow.com) (~1 hour)
4. Run `training/finetune_real_samples.py` — fine-tunes the NEU-DET-trained model for 10-20 epochs on your real images
5. This closes the domain gap and ensures the demo works reliably on your actual hardware

### Physical Demo Flow (What Judges See)

```
┌─────────────────────────────────────────────────────────┐
│                  LAPTOP SCREEN (split view)              │
│                                                         │
│  ┌─────────────────────┐  ┌──────────────────────────┐  │
│  │   Live Camera Feed  │  │   QC Dashboard           │  │
│  │                     │  │                          │  │
│  │   Defect detected!  │  │   Total inspected: 7     │  │
│  │   ┌──────┐         │  │   Passed: 4              │  │
│  │   │CRACK │ 96.3%   │  │   Rejected: 3            │  │
│  │   └──────┘         │  │                          │  │
│  │                     │  │   Last defect:           │  │
│  │   Morphology:       │  │   Type: Scratch          │  │
│  │   AspectRatio=0.87  │  │   Confidence: 96.3%      │  │
│  │   Eccentricity=0.92 │  │   SHAP: AspectRatio ↑    │  │
│  └─────────────────────┘  └──────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
              ▲                              │
              │ USB (webcam)                 │ USB (serial)
              │                              ▼
    ┌─────────┴──────┐              ┌────────────────┐
    │   USB Webcam   │              │  Arduino/ESP32 │
    │  (on tripod)   │              │                │
    └─────────┬──────┘              │  REJECT →      │
              │                     │   🔴 Red LED    │
              ▼                     │   🔊 Buzzer     │
    ┌─────────────────┐             │   ⚙️ Servo arm  │
    │  Steel sample   │             │                │
    │  (real metal    │             │  PASS →        │
    │   on desk)      │             │   🟢 Green LED  │
    └─────────────────┘             └────────────────┘
     ← desk lamp for                     │
       consistent lighting               ▼
                                   Servo pushes sample
                                   off the inspection area
```

**Step-by-step demo script (10 minutes):**

1. **Slide 1-2 (2 min)**: Architecture overview — dual-branch, morphology fusion, why it's novel
2. **Live demo (5 min)**:
   - Place a **clean** steel sample under webcam → Green LED, "PASS" on screen, count increments
   - Place a **scratched** sample → model detects, Red LED + buzzer + servo pushes it, SHAP shows "Aspect Ratio + Eccentricity drove this decision"
   - Place a **cracked** sample → different morphology profile, different SHAP explanation
   - Place a **pitted** sample → "Circularity + Texture Roughness" flagged
   - Show Grad-CAM overlay: "the model is looking at the actual defect, not the background"
3. **Results slides (2 min)**: Accuracy tables, robustness test (blur/noise/lowlight), ablation study
4. **Q&A (1 min)**

### MCU Integration

#### [NEW] `hardware/arduino_reject.ino`

```cpp
// Arduino sketch: receives REJECT/PASS via serial, controls servo + LEDs + buzzer
// Servo on pin 9, Red LED pin 2, Green LED pin 3, Buzzer pin 4
// Serial baud: 9600
```

#### [NEW] `hardware/serial_bridge.py`

```python
# Python module: inference loop calls serial_bridge.send("REJECT") or send("PASS")
# Uses pyserial, auto-detects Arduino COM port
# Graceful fallback if Arduino not connected (demo still works without hardware)
```

#### [NEW] `hardware/wiring_diagram.md`

- Pin-by-pin connection guide for Pulkit
- Circuit schematic (can draw in Fritzing or ASCII)
- Power requirements (USB-powered, no external supply needed)

---

## Verification Plan

### Automated Tests

```bash
# Unit tests
python -m pytest tests/ -v

# Reproduce paper's classification accuracy (should hit ~98.2%)
python training/train_paper_classifier.py

# Train detection pipeline
python training/train_yolo_baseline.py      # Stage 1
python training/train_morphology_fusion.py   # Stage 2

# Fine-tune on real samples (after collecting + annotating)
python training/finetune_real_samples.py

# Evaluate
python evaluation/evaluate.py --weights runs/morphology_fusion/best.pt
python evaluation/robustness_test.py --weights runs/morphology_fusion/best.pt
python evaluation/ablation.py
```

### Manual Verification

- **Real sample test**: Point webcam at each collected steel sample → verify bboxes, class labels, counts are correct
- **MCU integration test**: Verify serial REJECT/PASS triggers correct LED + servo + buzzer response
- **Dashboard integration**: API server → Akash's dashboard shows detections in real-time
- **Explainability check**: Grad-CAM heatmaps visually confirm attention is on defect regions, not background
- **Lighting robustness**: Test with desk lamp on/off, different angles — verify model still detects
- **Full dry run**: Complete 10-minute demo rehearsal with all hardware connected

---

## Team Responsibility Mapping

| Phase                                        | Primary Owner                      | Support              |
| -------------------------------------------- | ---------------------------------- | -------------------- |
| Camera + tripod + lighting rig               | Pulkit (Embedded Lead)             | Faizan               |
| **MCU wiring (Arduino/servo/LEDs/buzzer)**   | **Pulkit**                         | Faizan               |
| **Collect real steel samples (scrap metal)** | **All — everyone grab 2-3 pieces** | Pulkit coordinates   |
| **Capture + annotate real sample images**    | **Rahul (QA Lead)**                | Chethan              |
| Data pipeline + preprocessing                | Chethan (CV/ML Lead)               | Faizan               |
| Morphology encoder (Branch B)                | Chethan                            | Rahul (validation)   |
| YOLO backbone + fusion model                 | Chethan                            | Faizan (integration) |
| Training + hyperparameter tuning             | Chethan                            | Rahul                |
| **Fine-tune on real samples**                | **Chethan**                        | Rahul                |
| Evaluation + robustness testing              | Rahul (QA Lead)                    | Chethan              |
| API server + serial bridge                   | Faizan (Backend Lead)              | Pulkit               |
| Dashboard + UI                               | Akash (Dashboard Lead)             | Faizan               |
| Documentation + pitch deck                   | Akash                              | All                  |
| Real-time inference + MCU integration        | Faizan + Pulkit                    | Chethan              |
| **Demo rehearsal (full dry run)**            | **All**                            | —                    |

---

## Timeline Summary (21-Day Hackathon)

```mermaid
gantt
    title Morphology-Aware Crack Inspection — Build Timeline
    dateFormat  YYYY-MM-DD
    axisFormat  %d

    section Phase 1: Setup
    Environment + Dependencies     :a1, 2026-07-28, 1d
    Download NEU-DET + Convert     :a2, after a1, 1d
    Download Severstal + Convert   :a5, after a1, 2d
    Merge Datasets + Split         :a3, after a5, 1d

    section Phase 2: Branch B
    Preprocessing (CLAHE)          :b1, after a2, 1d
    Feature Extractor (11 desc)    :b2, after b1, 2d
    Attention Map (EDT)            :b3, after b1, 1d
    MLP Encoder                    :b4, after b2, 1d

    section Phase 3: Branch A + Fusion
    YOLO Backbone Setup            :c1, after a3, 2d
    Cross-Attention Module         :c2, after b4, 2d
    Full Model Integration         :c3, after c2, 2d

    section Phase 4: Training
    YOLO Baseline Training         :d1, after c1, 3d
    Morphology Fusion Training     :d2, after c3, 4d
    Paper Classifier Ablation      :d3, after d1, 2d

    section Phase 5: Evaluation
    Metrics + Confusion Matrix     :e1, after d2, 2d
    Robustness Testing             :e2, after e1, 1d
    Explainability (GradCAM/SHAP)  :e3, after e1, 2d
    Ablation Study                 :e4, after e1, 1d

    section Phase 6: Hardware + Demo
    Collect real steel samples      :h1, 2026-07-28, 5d
    MCU wiring (Pulkit)            :h2, 2026-07-30, 3d
    Capture real sample images     :h3, after h1, 2d
    Annotate real samples          :h4, after h3, 1d
    Fine-tune on real samples      :h5, after h4, 1d
    Serial bridge integration      :h6, after h2, 1d

    section Phase 7: Deployment
    Inference Pipeline             :f1, after d2, 2d
    API Server                     :f2, after f1, 1d
    Real-time Demo + MCU           :f3, after h6, 1d
    Model Export (ONNX)            :f4, after f1, 1d

    section Phase 8: Polish
    Unit Tests                     :g1, after c3, 3d
    Documentation                  :g2, after e3, 2d
    Pitch Deck                     :g3, after g2, 2d
    Full Demo Dry Run              :g4, after f3, 1d
```

---

## Key Technical Decisions

1. **YOLOv10 (matches approach doc)**: NMS-free architecture, end-to-end detection, consistent dual assignments for training. Lower latency than YOLOv8. Same Ultralytics ecosystem — `from ultralytics import YOLO; model = YOLO('yolov10n.pt')`.

2. **DSP preprocessing layer (matches approach doc)**: Spatial FIR/IIR filters + matrix normalization suppress sensor noise and normalize illumination BEFORE deep learning inference. This sits between camera capture and CLAHE — giving us a physics-informed preprocessing chain: Camera → DSP filters → CLAHE → morphology attention map → YOLO.

3. **Two-stage training**: Train YOLO detector first (stable bboxes), then add morphology fusion. Avoids the instability of training localization and morphology-fusion simultaneously from scratch.

4. **ROI-level morphology extraction at inference**: For each YOLO-detected box, crop the ROI, compute morphology features, run through encoder, fuse via cross-attention. This bridges the paper's classification-only design to our detection pipeline.

5. **NEU-DET + Severstal combined — ~5,000 images**: NEU-DET (1,800, bboxes) provides the foundation. Severstal from Kaggle (~3,000 defect patches, RLE→bbox converted) nearly triples the training data for better generalization. Same steel domain, compatible classes.

6. **Async two-pass real-time pipeline**: Main thread runs YOLO every frame at 60 FPS for smooth display + instant Arduino trigger. Background thread runs morphology extraction + cross-attention fusion every 5th frame for refined classification + SHAP explainability. This avoids the morphology computation bottleneck (EDT + skeletonization ~20-50ms per ROI) while keeping the display butter-smooth. Production vision systems work exactly this way.

7. **Real steel samples + domain adaptation fine-tuning**: NEU-DET provides the training foundation. 50-100 images captured from the actual webcam+lighting setup, annotated and used for 10-20 epoch fine-tune, closes the domain gap for a reliable live demo.

8. **MCU as PLC prototype**: Arduino/ESP32 serial interface prototypes the production ModbusTCP → Siemens PLC path described in the approach doc. Same logic (REJECT/PASS signal), different transport. Demo tells judges: "Production uses PLC + pneumatic rejectors. Our prototype validates the control logic."

9. **Demo material strategy**: Real scrap steel samples as primary demo. Paper printouts of NEU-DET images as backup in case lighting/camera doesn't cooperate with real metal on demo day.

10. **TensorRT optimization (matches approach doc)**: Export trained YOLOv10 to TensorRT FP16 for sub-10ms inference on RTX 4050. Benchmark PyTorch vs ONNX vs TensorRT latency in the evaluation.
