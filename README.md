# MMBCNet: A Dual-Modality Breast Cancer Detection System with Explainable AI and Adaptive Triage

> **Modality-Aware Deep Learning for Mammography and Ultrasound with Grad-CAM++ Explainability, DICOM Integration, and Confidence-Driven Clinical Triage**

---

## Abstract

We present **MMBCNet** (Multi-Modality Breast Cancer Network), a unified clinical decision-support framework designed for simultaneous analysis of mammographic and sonographic breast imaging data. The system integrates two independent, modality-optimised deep learning models — a **ConvNeXt-Small** backbone fine-tuned for 4-class mammographic classification achieving a validation AUROC of **0.9036**, and a dual-encoder **DenseNet121 + EfficientNetB3 feature-fusion** network for 3-class sonographic classification achieving **92.16% accuracy** — into a single, production-ready inference pipeline. MMBCNet couples these classifiers with a modality-specific preprocessing strategy, a **Grad-CAM++** explainability layer, native **DICOM** file support with metadata extraction, and a **confidence-based triage system** that automatically escalates uncertain or clinically concerning predictions for radiologist review. The full system is deployed through a **FastAPI** REST backend and a **React/Vite** interactive frontend, enabling seamless clinical workflow integration without requiring specialised infrastructure.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Dual-Modality Architecture](#2-dual-modality-architecture)
   - 2.1 [Mammography Model — ClinicalConvNeXt](#21-mammography-model--clinicalconvnext)
   - 2.2 [Sonography Model — DenseNet121 + EfficientNetB3 Fusion](#22-sonography-model--densenet121--efficientnetb3-fusion)
3. [Modality-Specific Preprocessing Pipelines](#3-modality-specific-preprocessing-pipelines)
   - 3.1 [Mammography Preprocessing](#31-mammography-preprocessing)
   - 3.2 [Sonography Preprocessing with CLAHE](#32-sonography-preprocessing-with-clahe)
   - 3.3 [DICOM Parsing and Metadata Extraction](#33-dicom-parsing-and-metadata-extraction)
4. [Explainability: Grad-CAM++ Implementation](#4-explainability-grad-campp-implementation)
   - 4.1 [Mammography Grad-CAM++](#41-mammography-grad-campp)
   - 4.2 [Sonography Grad-CAM++](#42-sonography-grad-campp)
5. [Inference Augmentation — Test-Time Augmentation (TTA)](#5-inference-augmentation--test-time-augmentation-tta)
6. [Clinical Triage and Flagging Logic](#6-clinical-triage-and-flagging-logic)
7. [Performance Metrics](#7-performance-metrics)
8. [API Endpoints](#8-api-endpoints)
9. [Technology Stack](#9-technology-stack)
10. [Setup and Usage](#10-setup-and-usage)
11. [Project Structure](#11-project-structure)
12. [Clinical Design Decisions](#12-clinical-design-decisions)

---

## 1. System Overview

MMBCNet addresses a fundamental limitation in existing breast cancer CAD (Computer-Aided Detection) systems: the exclusive focus on a single imaging modality. Clinical practice routinely employs both mammography and ultrasound imaging, which are complementary in lesion characterisation — mammography excels in detecting micro-calcifications and architectural distortions, while sonography is superior for distinguishing solid from cystic lesions and evaluating dense breast tissue.

MMBCNet bridges this gap by providing a **unified inference interface** that maintains modality-specific architectures and preprocessing while presenting a consistent, clinician-friendly output format. The key contributions of this system are:

- **Dual-modality coverage** within a single deployment
- **Modality-aware preprocessing** that replicates training-time conditions at inference
- **Pixel-level explainability** via Grad-CAM++ on spatially meaningful feature layers
- **Confidence-stratified triage** logic that flags predictions warranting radiologist review
- **DICOM-native ingestion** with structured patient and study metadata extraction
- **Test-Time Augmentation (TTA)** for sonography inference to reduce single-sample prediction variance

```
+-----------------------------------------------------------------------+
|                           MMBCNet System                              |
|                                                                       |
|  +--------------+    +-------------------------------------------+   |
|  |  Frontend    |    |              FastAPI Backend               |   |
|  |  React/Vite  |<-->|                                           |   |
|  |  Dashboard   |    |  +------------------+  +---------------+  |   |
|  +--------------+    |  | Mammography      |  | Sonography    |  |   |
|                      |  | Pipeline         |  | Pipeline      |  |   |
|  Input Formats:      |  |                  |  |               |  |   |
|  - JPEG/PNG          |  | ConvNeXt-Small   |  | DenseNet121   |  |   |
|  - DICOM (.dcm)      |  | + MLP Head       |  | + EfficientB3 |  |   |
|                      |  | 4 classes        |  | Fusion        |  |   |
|  Outputs:            |  | AUC 0.9036       |  | 3 classes     |  |   |
|  - Class label       |  +------------------+  +---------------+  |   |
|  - Confidence score  |                                           |   |
|  - Probabilities     |  +--------------------------------------+  |   |
|  - Grad-CAM++ image  |  | Grad-CAM++ Explainability            |  |   |
|  - Clinical flag     |  | + Confidence-based Triage Layer      |  |   |
|  - DICOM metadata    |  +--------------------------------------+  |   |
|                      +-------------------------------------------+   |
+-----------------------------------------------------------------------+
```

---

## 2. Dual-Modality Architecture

### 2.1 Mammography Model — ClinicalConvNeXt

The mammography classifier, `ClinicalConvNeXt`, is built on the **ConvNeXt-Small** architecture pre-trained on ImageNet-1k and fine-tuned on a 4-class mammographic dataset. ConvNeXt was selected over traditional ResNet variants due to its depthwise-separable convolution design, LayerNorm-based normalisation, and significantly improved gradient flow characteristics, which are particularly beneficial when fine-tuning on medical imaging datasets with limited samples.

#### Architecture Details

| Component | Configuration |
|---|---|
| **Backbone** | `convnext_small` (via `timm`) |
| **Backbone output dimension** | 768 (ConvNeXt-Small feature dimension) |
| **Classifier head — Layer 1** | `Linear(768 → 512)` + `BatchNorm1d(512)` + `GELU` + `Dropout(0.4)` |
| **Classifier head — Layer 2** | `Linear(512 → 256)` + `BatchNorm1d(256)` + `GELU` + `Dropout(0.3)` |
| **Classifier head — Output** | `Linear(256 → 4)` |
| **Number of classes** | 4 |
| **Class labels** | `Normal`, `Benign`, `Suspicious Malignant`, `Malignant` |
| **Activation in head** | GELU (Gaussian Error Linear Unit) |
| **Regularisation** | Dropout (0.4 and 0.3) + BatchNorm + Weight Decay |
| **Input resolution** | 512 x 512 x 3 |

The choice of **GELU activation** over ReLU is deliberate: GELU provides a smooth, probabilistically-motivated non-linearity that has been shown empirically to outperform ReLU in transformer-adjacent architectures. BatchNorm1d in the MLP head stabilises training dynamics when class distributions are imbalanced, as is characteristic of clinical breast imaging datasets.

#### Training Configuration

| Hyperparameter | Value |
|---|---|
| **Loss function** | `CrossEntropyLoss` with label smoothing `eps = 0.1` |
| **Optimiser** | AdamW |
| **Learning rate** | `1e-5` |
| **Weight decay** | `1e-4` |
| **Training framework** | PyTorch Lightning (`L.LightningModule`) |
| **Checkpoint epoch** | Epoch 9 (best validation AUC) |
| **Validation AUROC** | **0.9036** |
| **Evaluation metrics** | Accuracy, AUROC, F1-Score, Recall, Specificity (all macro-averaged) |

> **Label smoothing at eps = 0.1** converts hard one-hot targets to soft targets (`0.025` for non-target classes, `0.925` for the true class in the 4-class case). This prevents the model from becoming over-confident on ambiguous boundary cases — a critical property when the decision margin between `Suspicious Malignant` and `Malignant` must remain calibrated for clinical use.

#### Grad-CAM++ Target Layer

Grad-CAM++ is applied to the **last block of the final ConvNeXt stage** (`backbone.stages[-1].blocks[-1]`). This layer contains the highest-level semantic feature maps prior to global average pooling, ensuring that the generated attention maps correspond to the most discriminative spatial regions (i.e., lesion sites, calcification clusters, architectural distortions) rather than low-level texture gradients.

---

### 2.2 Sonography Model — DenseNet121 + EfficientNetB3 Fusion

The sonography classifier employs a **dual-encoder feature fusion** architecture that combines the complementary representational strengths of two established backbone networks:

- **DenseNet121**: Known for dense skip connections that re-use feature maps across layers, promoting strong gradient flow and efficient parameter use — particularly beneficial for capturing fine-grained textural features in ultrasound images (speckle patterns, posterior shadowing, margin characteristics).
- **EfficientNetB3**: A compound-scaled network that optimises width, depth, and resolution simultaneously using a principled scaling coefficient. EfficientNetB3 captures global morphological features (lesion shape, boundary echogenicity) that complement DenseNet121's local texture sensitivity.

The two encoder branches are concatenated at a **feature fusion layer** (`feature_fusion`), forming a joint representation that is subsequently passed to a classification head.

#### Architecture Details

| Component | Configuration |
|---|---|
| **Encoder 1** | DenseNet121 (feature extractor) |
| **Encoder 2** | EfficientNetB3 (feature extractor) |
| **Fusion strategy** | Feature-level concatenation (`feature_fusion` layer) |
| **Activation** | Mish (`tf.keras.activations.mish`) |
| **Output head** | Dense classifier (`classifier` layer) |
| **Number of classes** | 3 |
| **Class labels** | `Benign`, `Malignant`, `Normal` |
| **Input resolution** | 300 x 300 x 3 |
| **Framework** | TensorFlow / Keras |
| **Saved accuracy** | **92.16%** (model filename: `Frozen92.16.keras`) |

The use of **Mish activation** (`f(x) = x * tanh(softplus(x))`) throughout the sonography network is particularly noteworthy. Mish is a self-regularised non-monotonic activation function that preserves small negative values, enabling richer gradient flow compared to ReLU and demonstrating superior performance in image classification tasks. Its use here is consistent with the custom object registration in the model loading code (`custom_objects={'mish': tf.keras.activations.mish}`).

#### Compiled Metrics

| Metric | Configuration |
|---|---|
| **Accuracy** | Standard categorical accuracy |
| **AUC** | Multi-label AUC with `num_labels=3`, `multi_label=True` |

---

## 3. Modality-Specific Preprocessing Pipelines

A fundamental design principle in MMBCNet is that **inference-time preprocessing must exactly replicate training-time preprocessing**. Deviations between training and inference preprocessing are a well-known source of performance degradation in deployed medical imaging systems. Each modality therefore has a fully independent preprocessing function.

### 3.1 Mammography Preprocessing

The mammography pipeline implements a clinically-informed preprocessing sequence operating on raw grayscale JPEG/PNG or DICOM input:

```
Raw Image Input (grayscale or DICOM)
        |
        v
  [1. Grayscale Conversion]
        Eliminates colour-channel artefacts from scanner overlays
        |
        v
  [2. Corner Watermark Removal]
        Top-right region (4% H x 15% W) zeroed if mean > 1.5x image mean
        Removes bright scanner annotation text before tissue analysis
        |
        v
  [3. Otsu Breast-Region Crop]
        Binarise with Otsu threshold, find bounding box of foreground mask,
        crop with 5% margin padding on all sides
        |
        v
  [4. Intensity Normalisation]
        Min-max scale to [0, 255], then z-score shift to
        target mean=26.0, target std=49.0 (training dataset statistics)
        |
        v
  [5. Aspect-Preserving Resize + Zero-Pad]
        Scale longest side to 512px via BICUBIC interpolation,
        zero-pad shorter axis to reach 512x512 square canvas
        |
        v
  [6. 3-Channel Replication]
        Stack grayscale channel to (512, 512, 3) for ImageNet-pretrained backbone
        |
        v
  [7. ImageNet Normalisation — Albumentations]
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        |
        v
  PyTorch Tensor -> Model Inference
```

**Key design decisions:**

- **Otsu-based breast crop** eliminates background paddle regions and scanner borders that would otherwise dominate the feature map, forcing the model to attend to tissue regions.
- **Brightness normalisation to fixed statistics** (mean=26.0, std=49.0) corrects for inter-scanner brightness variations, ensuring consistent input distributions regardless of the acquisition system.
- **Aspect-ratio preserving resize with zero-padding** prevents geometric distortion of lesion morphology, which is diagnostically significant in mammography.

### 3.2 Sonography Preprocessing with CLAHE

The sonography pipeline is deliberately lighter, reflecting that ultrasound images have inherently lower resolution and different noise characteristics (speckle noise vs. photon noise in X-ray modalities):

```
Raw Image Input (RGB)
        |
        v
  [1. RGB Conversion]
        Normalises colour-space representation across scanners
        |
        v
  [2. Resize to 300 x 300]
        Matches model input specification (bicubic-equivalent via PIL)
        |
        v
  [3. CLAHE Enhancement in LAB colour space]
        Contrast Limited Adaptive Histogram Equalisation
        Applied exclusively to the L (luminance) channel
        clipLimit=1.5, tileGridSize=(8, 8)
        Enhances local contrast without amplifying speckle noise
        |
        v
  Float32 Array [0–255] -> TTA (3 passes) -> Model Inference
```

**CLAHE in the LAB colour space** is applied exclusively to the **L (luminance) channel**, preserving colour chromaticity while enhancing local contrast in tissue regions. This mimics the sonographer's visual adaptation to low-contrast lesion margins — the most challenging aspect of ultrasound interpretation. The clip limit of 1.5 prevents over-amplification of speckle noise while still improving lesion visibility.

### 3.3 DICOM Parsing and Metadata Extraction

MMBCNet natively supports DICOM file ingestion with a multi-level detection heuristic:

1. **Extension check**: `.dcm` suffix
2. **Magic byte check**: bytes `128:132 == b"DICM"` (standard DICOM preamble)
3. **Force-parse fallback**: `pydicom.dcmread(..., force=True)` for legacy ACR-NEMA DICOMs without the 128-byte preamble

Upon successful DICOM parse, the following metadata fields are extracted and returned alongside the prediction:

| DICOM Tag | Field | Clinical Relevance |
|---|---|---|
| `PatientName` | Patient name | Patient identification |
| `PatientID` | Patient ID | EMR linkage |
| `PatientBirthDate` | Date of birth | Age-based risk stratification |
| `PatientSex` | Sex | Demographic data |
| `StudyDate` | Study date | Temporal tracking |
| `StudyDescription` | Study description | Protocol context |
| `Modality` | Imaging modality | Acquisition type confirmation |
| `AccessionNumber` | Accession number | RIS/PACS integration |
| `InstitutionName` | Institution | Site-level tracking |
| `ReferringPhysicianName` | Referring physician | Clinical workflow routing |

VOI LUT (Value of Interest Lookup Table) transformation is applied when available, ensuring that the pixel values used for inference correspond to the clinically meaningful windowing configuration embedded in the DICOM header.

---

## 4. Explainability: Grad-CAM++ Implementation

MMBCNet employs **Gradient-weighted Class Activation Mapping++ (Grad-CAM++)** for both modalities. Grad-CAM++ extends the original Grad-CAM by computing pixel-wise weighting coefficients using second-order gradient information, resulting in better localisation of fine-grained discriminative regions — particularly important for small lesions (micro-calcifications in mammography, sub-centimetre nodules in sonography).

The generalised Grad-CAM++ channel weight for class c and feature channel k is:

```
w_k^c = SUM_{i,j} [ alpha_{ij}^{kc} * ReLU(dS^c / dA_{ij}^k) ]

where the second-order alpha weights are:

alpha_{ij}^{kc} = (d^2 S^c / d(A_{ij}^k)^2)
                  -------------------------------------------
                  2*(d^2 S^c / d(A_{ij}^k)^2) + SUM_{a,b} A_{ab}^k * (d^3 S^c / d(A_{ij}^k)^3)
```

### 4.1 Mammography Grad-CAM++

- **Target layer**: `backbone.stages[-1].blocks[-1]` — the final block of the last ConvNeXt hierarchical stage
- **Implementation**: `pytorch-grad-cam` library (`GradCAMPlusPlus` class)
- **Target class**: Predicted class (argmax of softmax output)
- **Overlay**: `show_cam_on_image` with RGB jet colourmap

The ConvNeXt-Small has 4 hierarchical stages with progressive spatial downsampling. The final stage block operates on the most semantically rich, spatially compact feature maps, making it the optimal target for Grad-CAM++ without sacrificing spatial resolution to the point where localisation becomes ambiguous.

### 4.2 Sonography Grad-CAM++

The sonography Grad-CAM++ implementation is a **fully custom port** of the training notebook methodology, implemented directly in TensorFlow using `tf.GradientTape`. This ensures exact parity between heatmaps produced during training-phase qualitative evaluation and inference-phase explanations.

**Target layer selection** uses an automated heuristic:
1. Identify all `GlobalAveragePooling2D` / `GlobalMaxPooling2D` layers in the model
2. Find the last 4-D feature-map layer (spatial output `[N, H, W, C]`) that precedes the final pooling operation
3. This avoids internal GAP layers within attention blocks, anchoring on the true final convolutional feature representation

**Post-processing pipeline for heatmap quality:**

| Step | Parameter | Value | Rationale |
|---|---|---|---|
| Percentile thresholding | `threshold_percentile` | 45th percentile | Suppresses low-activation background noise |
| Gaussian smoothing | `blur_kernel` | 15x15 | Spatially smooths surviving activation blobs |
| Gamma correction | `gamma` | 1.5 | Sharpens peak activations, fades diffuse tail |
| Alpha blending | `max_alpha` | 0.65 | Preserves original image while highlighting ROI |

The final heatmap overlay uses **per-pixel alpha blending**:

```
overlay[i,j] = original[i,j] * (1 - alpha[i,j]) + colormap[i,j] * alpha[i,j]

where alpha[i,j] = heatmap[i,j] * max_alpha
```

This ensures that maximally activated regions receive full colour encoding while low-activation regions remain visually transparent, preserving anatomical context throughout.

---

## 5. Inference Augmentation — Test-Time Augmentation (TTA)

For the sonography model, **Test-Time Augmentation (TTA)** is applied during inference to reduce prediction variance from single-sample stochasticity. Three forward passes are computed:

| Pass | Augmentation |
|---|---|
| Pass 1 | Original image |
| Pass 2 | Horizontal flip (`tf.image.flip_left_right`) |
| Pass 3 | Vertical flip (`tf.image.flip_up_down`) |

The final prediction is the **element-wise mean** of the three softmax probability vectors. This ensemble-over-augmentations strategy is particularly effective for ultrasound images, where the spatial orientation of a lesion may vary across examinations and the model should be invariant to such transformations.

TTA is applied for **both single-image and bulk inference** in the sonography pipeline, and also within the Grad-CAM++ computation where TTA-averaged probabilities determine the target class for gradient computation.

> Mammography TTA is intentionally omitted: the breast-crop and aspect-preserving resize already normalise geometric variation, and horizontal flips change the laterality context (left vs. right breast orientation), which carries diagnostic significance.

---

## 6. Clinical Triage and Flagging Logic

A core differentiator of MMBCNet is its **post-prediction clinical triage layer** that goes beyond a simple argmax classification. The flagging system surfaces cases where the model's output warrants mandatory radiologist review.

### Mammography Flag Logic

Three escalation conditions are implemented:

| Condition | Trigger | Clinical Rationale |
|---|---|---|
| **Suspicious Malignant predicted** | `pred_class == SUSPMAL` | Any suspicion of malignancy requires radiologist confirmation |
| **Benign challenged by malignant spectrum** | `pred_class == BENIGN` AND `p(SuspMal) + p(Mal) > 0.35` | Model predicts benign but aggregate malignant probability mass exceeds safety threshold |
| **Low-confidence Malignant** | `pred_class == MALIGNANT` AND `confidence < 0.50` | Malignant prediction with less than 50% confidence is insufficient for clinical action |

The **malignant spectrum threshold of 0.35** is calibrated to catch cases where the combined probability of the two malignant classes is non-trivial even under a benign top-1 prediction — precisely the ambiguous cases that most frequently result in missed diagnoses.

### Sonography Flag Logic

| Condition | Trigger |
|---|---|
| **Low confidence (non-malignant classes)** | `confidence < 0.70` |
| **Low-confidence Malignant** | `pred_class == MALIGNANT` AND `confidence < 0.60` |

The **stricter threshold for malignant predictions (0.60 vs. 0.70)** reflects the asymmetric cost of false negatives vs. false positives in oncological screening: a missed malignancy has substantially greater clinical consequence than an unnecessary follow-up study.

---

## 7. Performance Metrics

### Mammography

| Metric | Value | Evidence Source |
|---|---|---|
| **Validation AUROC** | **0.9036** | Checkpoint filename: `phase2-epoch=09-val_auc=0.9036.ckpt` |
| **Best checkpoint epoch** | Epoch 9 | Checkpoint filename |
| **Metrics tracked during training** | Accuracy, AUROC, F1-Score (macro), Recall (macro), Specificity (macro) | `ClinicalConvNeXt` metric registration |

### Sonography

| Metric | Value | Evidence Source |
|---|---|---|
| **Accuracy** | **92.16%** | Keras model filename: `Frozen92.16.keras` |
| **Metrics tracked during training** | Accuracy, AUC (multi-label, 3-class) | Keras model compile configuration |

### Inference Configuration Comparison

| Property | Mammography | Sonography |
|---|---|---|
| Framework | PyTorch + PyTorch Lightning | TensorFlow / Keras |
| Backbone | ConvNeXt-Small | DenseNet121 + EfficientNetB3 Fusion |
| Input size | 512 x 512 x 3 | 300 x 300 x 3 |
| Output classes | 4 | 3 |
| Output activation | Softmax | Softmax |
| TTA at inference | No | Yes (3 augmented passes) |
| Grad-CAM++ | Yes (pytorch-grad-cam) | Yes (custom TensorFlow GradientTape) |
| DICOM support | Yes | Yes |
| Bulk inference | Yes (no Grad-CAM) | Yes (no Grad-CAM) |
| Compute device | CUDA (fallback: CPU) | TensorFlow GPU/CPU auto-detect |

---

## 8. API Endpoints

The FastAPI backend exposes the following REST endpoints:

| Method | Endpoint | Description | Returns |
|---|---|---|---|
| `POST` | `/predict/mammo` | Single mammogram inference | Prediction, confidence, probabilities, flag, Grad-CAM++ (base64 PNG), DICOM metadata |
| `POST` | `/predict/sono` | Single sonogram inference | Prediction, confidence, probabilities, flag, Grad-CAM++ (base64 PNG), DICOM metadata |
| `POST` | `/predict/mammo/bulk` | Batch mammogram inference | List of predictions, confidences, flags (no Grad-CAM) |
| `POST` | `/predict/sono/bulk` | Batch sonogram inference | List of predictions, confidences, flags (no Grad-CAM) |
| `GET` | `/health` | System health check | Model load status, compute device, input sizes |

### Example Response — `/predict/mammo`

```json
{
  "modality": "Mammography",
  "filename": "case_042.dcm",
  "prediction": "Suspicious Malignant",
  "confidence": 0.7812,
  "probabilities": {
    "Normal": 0.0341,
    "Benign": 0.1203,
    "Suspicious Malignant": 0.7812,
    "Malignant": 0.0644
  },
  "flagged": true,
  "flag_reasons": ["Suspicious Malignant predicted — mandatory review"],
  "gradcam_image_b64": "<base64-encoded PNG string>",
  "dicom_metadata": {
    "patient_name": "Doe^Jane",
    "patient_id": "PAT-00421",
    "study_date": "20241015",
    "modality": "MG",
    "institution": "General Hospital"
  }
}
```

### Example Response — `/predict/sono`

```json
{
  "modality": "Sonography",
  "filename": "sono_001.png",
  "prediction": "Malignant",
  "confidence": 0.5823,
  "probabilities": {
    "Benign": 0.2191,
    "Malignant": 0.5823,
    "Normal": 0.1986
  },
  "flagged": true,
  "flag_reasons": ["Low confidence: 0.582 < 0.60"],
  "gradcam_image_b64": "<base64-encoded PNG string>",
  "dicom_metadata": null
}
```

---

## 9. Technology Stack

### Backend

| Component | Library / Framework | Notes |
|---|---|---|
| API server | FastAPI + Uvicorn | Async, production-ready REST API |
| Deep learning (mammography) | PyTorch + timm | CUDA-capable, ConvNeXt-Small |
| Training framework | PyTorch Lightning | Checkpoint management, metric tracking |
| Deep learning (sonography) | TensorFlow 2.x / Keras | DenseNet121 + EfficientNetB3 fusion |
| Grad-CAM++ (mammography) | pytorch-grad-cam | `GradCAMPlusPlus` class |
| Image preprocessing | Albumentations | Composable transform pipeline |
| Image I/O | OpenCV, Pillow, scikit-image | Multi-format support |
| DICOM handling | pydicom | VOI LUT, ACR-NEMA and standard DICOM |
| Numerical computation | NumPy | Core array operations |

### Frontend

| Component | Library / Framework |
|---|---|
| UI framework | React 18 |
| Build tool | Vite |
| Language | TypeScript |
| Styling | Tailwind CSS |
| HTTP client | Native Fetch API |
| Image display | Base64 PNG overlay rendering |

---

## 10. Setup and Usage

### Prerequisites

- Python 3.9+
- Node.js 18+
- CUDA toolkit (optional, for GPU acceleration)
- Model files (download separately):
  - `phase2-epoch=09-val_auc=0.9036.ckpt` — mammography model checkpoint
  - `Frozen92.16.keras` — sonography Keras model

### Backend Setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # Linux / macOS

# 2. Install Python dependencies
pip install fastapi uvicorn torch timm torchmetrics lightning \
            tensorflow albumentations opencv-python \
            pillow scikit-image pytorch-grad-cam pydicom numpy

# 3. Place model files in project root (or set environment variables)
# set MAMMO_CKPT_PATH=C:\path\to\phase2-epoch=09-val_auc=0.9036.ckpt
# set SONO_MODEL_PATH=C:\path\to\Frozen92.16.keras

# 4. Start the backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend Setup

```bash
# 1. Install Node dependencies
npm install

# 2. Run development server (connects to backend at localhost:8000)
npm run dev

# 3. Build production bundle
npm run build
```

The frontend development server runs on `http://localhost:5173`. CORS is pre-configured for ports `5173` and `4173`.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MAMMO_CKPT_PATH` | `./phase2-epoch=09-val_auc=0.9036.ckpt` | Path to mammography PyTorch Lightning checkpoint |
| `SONO_MODEL_PATH` | `./Frozen92.16.keras` | Path to sonography Keras saved model |

---

## 11. Project Structure

```
MMBCNet/
|-- main.py                                     # FastAPI backend — full inference pipeline
|-- debug_gradcam.py                            # Grad-CAM++ standalone diagnostic utility
|-- index.html                                  # Vite frontend entry point
|-- src/
|   |-- App.tsx                                 # Root React application component
|   |-- Dashboard.tsx                           # Main clinical dashboard UI
|   |-- index.css                               # Global styles
|   |-- main.tsx                                # React entry point
|   +-- vite-env.d.ts                           # Vite TypeScript declarations
|-- sono_hosp/                                  # Sample sonography test images (48 PNG)
|   +-- s (1).png ... s (48).png
|-- GradCAMPP_MMBCNet_Sonography_(1).ipynb      # Grad-CAM++ training/evaluation notebook
|-- MMBCNet_Project_and_Paper_Notes.md          # Internal implementation notes
|-- README.md                                   # This document
|-- vite.config.ts                              # Vite build configuration
|-- tsconfig.json                               # TypeScript compiler configuration
|-- tailwind.config.js                          # Tailwind CSS configuration
|-- postcss.config.js                           # PostCSS configuration
+-- package.json                                # Node.js dependencies and scripts
```

---

## 12. Clinical Design Decisions

### Why Two Separate Models Instead of One Unified Network?

Mammography and sonography have fundamentally different image characteristics:

- **Mammography**: High resolution, grayscale, X-ray physics (absorption contrast), dominated by structural density features, micro-calcifications, and architectural distortions
- **Sonography**: Lower resolution, RGB (scanner overlay), acoustic physics (reflection and scattering), dominated by texture, posterior shadowing, and echogenicity features

A single shared backbone would require a compromise in preprocessing and feature learning that sub-optimally serves both modalities. MMBCNet uses task-specific architectures and preprocessing to achieve the best possible performance on each imaging type independently, without cross-modal interference.

### Why ConvNeXt for Mammography and DenseNet121+EfficientNetB3 Fusion for Sonography?

**ConvNeXt-Small** for mammography benefits from:
- ImageNet pre-training providing robust low-level feature initialisation transferable to medical images
- Depthwise convolutions efficiently capturing long-range spatial dependencies across large-field mammograms
- Proven fine-tuning stability in low-sample medical imaging regimes
- Hierarchical feature extraction with progressive spatial downsampling well-suited to the 512px input

**DenseNet121 + EfficientNetB3 Fusion** for sonography benefits from:
- DenseNet121's dense skip connections for capturing fine speckle texture patterns unique to ultrasound
- EfficientNetB3's compound scaling for holistic lesion shape and global structure understanding
- Feature-level concatenation creating a richer joint representation than either single backbone alone, covering both local texture and global morphology simultaneously

### Why Grad-CAM++ Over Standard Grad-CAM?

Grad-CAM++ produces sharper, more precise activation maps by using **second-order gradient information** to independently weight each spatial position. For clinical explainability, the difference is diagnostically significant: standard Grad-CAM tends to produce broad, diffuse heat maps that may encompass entire breast quadrants, while Grad-CAM++ localises to specific lesion sub-regions — making it directly usable as a visual audit tool by radiologists and as a qualitative validation mechanism for model behaviour.

### Why Confidence-Based Triage Over Fixed-Threshold Classification?

Clinical deployment of deep learning models differs fundamentally from benchmark evaluation: a model that is correct 91% of the time still generates erroneous outputs in 9% of cases. The confidence-based triage layer provides a safety mechanism that:

1. Identifies predictions near the decision boundary (low confidence)
2. Specifically escalates any suspicion of malignancy regardless of confidence
3. Catches `Benign` predictions that carry non-trivial residual malignant probability mass
4. Routes these cases to radiologist review rather than acting autonomously

This transforms MMBCNet from a replacement system into a **collaborative augmentation tool** — one that handles clear cases efficiently while appropriately escalating uncertainty.

---

## Citation

If you use MMBCNet or build upon this work, please cite:

```bibtex
@misc{mmbcnet2024,
  title     = {MMBCNet: A Dual-Modality Breast Cancer Detection System with
               Explainable AI and Adaptive Clinical Triage},
  author    = {spider-spg},
  year      = {2024},
  url       = {https://github.com/spider-spg/BDSS-MMBCNet},
  note      = {Mammography Validation AUROC: 0.9036 | Sonography Accuracy: 92.16%}
}
```

---

## License

This project is provided for academic and research purposes. Clinical deployment must be preceded by appropriate regulatory review and validation on the target patient population and imaging equipment.

---

*MMBCNet — Bridging mammography and sonography with modality-aware deep learning, pixel-level explainability, and clinician-centred adaptive triage.*
