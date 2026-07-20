# AlzheimerNet — EEG-Based Dementia Classification

> **Classify Alzheimer's Disease, Frontotemporal Dementia, and Cognitively Normal subjects from resting-state EEG using a hybrid EfficientNet-B3 + CBAM + Transformer architecture with explainable AI.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python)](https://python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Web-Streamlit-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![MNE](https://img.shields.io/badge/EEG-MNE--Python-4A90D9?style=flat-square)](https://mne.tools/)
[![OpenNeuro](https://img.shields.io/badge/Data-OpenNeuro%20ds004504-green?style=flat-square)](https://openneuro.org/datasets/ds004504)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

---

## Executive Summary

AlzheimerNet is a deep learning pipeline that classifies resting-state EEG recordings into three diagnostic categories — Alzheimer's Disease (AD), Frontotemporal Dementia (FTD), and Cognitively Normal (CN). The pipeline converts raw EEG signals into time-frequency scalograms via Continuous Wavelet Transform (CWT), then feeds them into a hybrid CNN-Transformer architecture with attention mechanisms. A Streamlit web application enables real-time inference with Grad-CAM explainability visualizations.

The primary problem it solves is providing an automated, interpretable screening tool for dementia classification from non-invasive, low-cost EEG recordings — making neurological assessment more accessible than MRI-based methods.

---

## Table of Contents

1. [Key Features](#key-features)
2. [Tech Stack](#tech-stack)
3. [System Architecture](#system-architecture)
4. [Project Structure](#project-structure)
5. [Pipeline Deep-Dive](#pipeline-deep-dive)
6. [Workflow & Control Flow](#workflow--control-flow)
7. [Results](#results)
8. [Configuration](#configuration)
9. [Installation & Setup](#installation--setup)
10. [Usage Guide](#usage-guide)
11. [Dataset](#dataset)
12. [Model Architecture](#model-architecture)
13. [Explainability (Grad-CAM)](#explainability-grad-cam)
14. [Deployment](#deployment)
15. [Known Limitations & Future Work](#known-limitations--future-work)
16. [References](#references)
17. [License](#license)

---

## Key Features

### 1. Multi-Stage EEG Preprocessing
Raw `.set` (EEGLAB) files are loaded via MNE-Python and processed through a clinical-grade pipeline: bandpass filter (0.5–45 Hz), notch filter (50 Hz), amplitude-based artifact rejection (300 uV threshold), z-score normalization, and 5-second windowed segmentation with configurable overlap.

### 2. CWT Scalogram Generation
Each EEG segment is converted into a 224x224 RGB time-frequency image using the Morlet wavelet transform (`pywt`). Frequencies span 1–45 Hz across 22 logarithmically-spaced bins. The pipeline uses OpenCV colormaps for fast rendering (~47 minutes for 13K scalograms on RTX 3050).

### 3. Hybrid EfficientNet-B3 + CBAM + Transformer Architecture
- **EfficientNet-B3**: Pretrained CNN backbone extracts spatial features (1536 channels, 7x7 feature maps)
- **CBAM**: Channel + Spatial attention refines feature maps
- **Transformer Encoder**: 4-layer, 12-head self-attention captures global temporal dependencies
- **Classification Head**: Global Average Pooling -> Dropout (0.6) -> Linear -> Softmax

### 4. Class-Imbalanced Training
Handles AD:1.0, CN:1.24, FTD:1.57 ratio via weighted cross-entropy loss and weighted random sampling. Data augmentation includes RandomHorizontalFlip, ColorJitter, RandomAffine, GaussianBlur, RandomGrayscale, and RandomErasing.

### 5. Mixed Precision & Gradient Accumulation
Optimized for constrained hardware (RTX 3050 6GB):
- Automatic Mixed Precision (AMP) via `torch.amp.autocast`
- Gradient accumulation (effective batch x2)
- Early stopping with patience-based checkpointing

### 6. Streamlit Web Application
Interactive UI with four pages:
- **Home**: Architecture overview and dataset statistics
- **Classify EEG**: Upload `.set` files, view scalograms, get predictions with confidence scores
- **Batch Analysis**: Process multiple files, download CSV results
- **About**: Methodology and references

### 7. Grad-CAM Explainability
Highlights discriminative time-frequency regions in scalograms that drove the model's prediction. Warm colors indicate regions most important for classification.

### 8. Auto-Download Model from Hugging Face Hub
The Streamlit app automatically downloads the trained checkpoint from a public Hugging Face repository on first load — no manual file transfer needed.

---

## Tech Stack

### Backend (Python)

| Library | Version | Role |
|---|---|---|
| Python | >=3.11 | Runtime |
| PyTorch | >=2.1 | Deep learning framework; model training and inference |
| timm | >=0.9 | EfficientNet-B3 pretrained backbone |
| MNE-Python | >=1.5 | EEG loading, filtering, preprocessing |
| SciPy | >=1.10 | Signal processing (bandpass, notch filters) |
| NumPy | >=1.24 | Array operations |
| pandas | >=1.5 | Data handling (metadata CSV) |
| scikit-learn | >=1.3 | Stratified splitting, metrics (F1, Cohen's kappa) |
| PyWavelets | >=1.5 | CWT scalogram generation |
| OpenCV | >=4.5 | Fast colormap rendering for scalograms |
| Matplotlib | >=3.7 | Training plots, class distribution |
| Pillow | >=9.0 | Image processing |

### Web Application

| Library | Version | Role |
|---|---|---|
| Streamlit | >=1.28 | Interactive web UI |
| huggingface_hub | >=0.20 | Auto-download model checkpoint |

### Deployment

| Platform | Role |
|---|---|
| Streamlit Community Cloud | Free hosting of Streamlit app |
| Hugging Face Hub | Model checkpoint storage (public repo) |
| Docker | Containerized deployment |

---

## System Architecture

```mermaid
graph TB
    subgraph Data["Data Pipeline"]
        RAW["Raw EEG .set Files"] --> LOAD["MNE-Python Loader"]
        LOAD --> PRE["Preprocessing\n(Bandpass, Notch, Artifact Rejection)"]
        PRE --> SEG["Window Segmentation\n(5s windows)"]
        SEG --> CWT["CWT Scalogram Generation\n(Morlet Wavelet, 224x224)"]
    end

    subgraph Model["AlzheimerNet Architecture"]
        CWT --> EN["EfficientNet-B3 Backbone\n(Pretrained on ImageNet)"]
        EN --> CBAM["CBAM Attention\n(Channel + Spatial)"]
        CBAM --> TF["Transformer Encoder\n(4 layers, 12 heads)"]
        TF --> GAP["Global Average Pooling"]
        GAP --> DROP["Dropout (0.6)"]
        DROP --> FC["Linear (3 classes)"]
        FC --> SM["Softmax"]
    end

    subgraph Output["Prediction"]
        SM --> PRED["AD / FTD / CN"]
        PRED --> CONF["Confidence Score"]
        PRED --> GCAM["Grad-CAM Explanation"]
    end

    subgraph Deploy["Deployment"]
        PRED --> WEB["Streamlit Web App"]
        MODEL[("Hugging Face Hub\n(best_model.pth)")] -.->|"auto-download"| WEB
    end
```

---

## Project Structure

```
alzheimer-eeg-classifier/
│
├── src/                            ← Core library
│   ├── config.py                   ← Centralized hyperparameters & paths (EEGConfig, ModelConfig)
│   │
│   ├── data/
│   │   ├── eeg_loader.py           ← Load participants.tsv, subject paths, raw EEG
│   │   ├── preprocessing.py        ← Full pipeline: filter, notch, artifact rejection, windowing
│   │   ├── scalogram.py            ← CWT scalogram generation (pywt + OpenCV)
│   │   ├── dataset.py              ← PyTorch Dataset + weighted sampler
│   │   └── augmentation.py         ← Train/val transforms (strong augmentation for overfitting)
│   │
│   ├── models/
│   │   ├── efficientnet_cbam.py    ← CBAM attention module (Channel + Spatial gates)
│   │   ├── transformer.py          ← Transformer encoder with positional encoding
│   │   └── hybrid_model.py         ← AlzheimerNet: EfficientNet-B3 + CBAM + Transformer
│   │
│   ├── training/
│   │   ├── trainer.py              ← Training loop (AMP, early stopping, grad accumulation)
│   │   ├── losses.py               ← Weighted cross-entropy for class imbalance
│   │   └── metrics.py              ← Accuracy, F1, Cohen's kappa
│   │
│   ├── evaluation/
│   │   ├── evaluate.py             ← Metrics computation + confusion matrix
│   │   └── gradcam.py              ← Grad-CAM explainability
│   │
│   └── utils/
│       ├── seed.py                 ← Reproducibility (seed everything)
│       ├── logging.py              ← Consistent logging across modules
│       └── visualization.py        ← Plot training history, class distribution, scalogram gallery
│
├── scripts/                        ← Executable scripts
│   ├── generate_scalograms.py      ← Batch CWT scalogram generation (multiprocessing)
│   ├── train.py                    ← Training with StratifiedGroupKFold (subject-wise split)
│   ├── evaluate.py                 ← Evaluation on test set
│   ├── cross_validation.py         ← N-fold stratified cross-validation
│   └── create_slim_checkpoint.py   ← Strip optimizer states for deployment (~200MB vs 1.5GB)
│
├── app/                            ← Streamlit web application
│   ├── app.py                      ← Main UI (Home, Classify, Batch, About)
│   ├── model_loader.py             ← Model loading, HF auto-download, inference
│   └── requirements.txt            ← Deployment-specific dependencies
│
├── outputs/                        ← Generated artifacts (gitignored)
│   ├── scalograms/                 ← 13,236 CWT scalogram PNGs + metadata.csv
│   ├── checkpoints/                ← best_model.pth, best_model_slim.pth
│   ├── logs/                       ← TensorBoard / training logs
│   └── results/                    ← Metrics, plots, Grad-CAM outputs
│
├── notebooks/
│   └── exploratory_analysis.ipynb  ← EDA notebook
│
├── dataset/                        ← EEG data (OpenNeuro ds004504, gitignored)
│
├── requirements.txt                ← Python dependencies (>= constraints)
├── runtime.txt                     ← Python version for Streamlit Cloud
├── Dockerfile                      ← Docker deployment
└── README.md                       ← This file
```

---

## Pipeline Deep-Dive

### 1. EEG Preprocessing (`src/data/preprocessing.py`)

| Step | Parameters | Purpose |
|------|-----------|---------|
| Bandpass Filter | 0.5–45 Hz, 4th order Butterworth | Remove DC offset and high-frequency noise |
| Notch Filter | 50 Hz, quality factor 30 | Remove power line interference |
| Artifact Rejection | 300 uV peak-to-peak threshold | Remove muscle/movement artifacts |
| Normalization | Z-score per channel | Standardize amplitude across subjects |
| Windowing | 5s segments, 0% overlap | Create fixed-length input for CNN |

### 2. CWT Scalogram Generation (`src/data/scalogram.py`)

| Parameter | Value |
|-----------|-------|
| Wavelet | Morlet (`cmor1.5-1.0`) |
| Frequency range | 1–45 Hz |
| Frequency bins | 22 (logarithmically spaced) |
| Output size | 224 x 224 x 3 (RGB) |
| Colormap | `cv2.COLORMAP_JET` |
| Amplitude normalization | 0–255 uint8 |

### 3. Training Configuration (`src/config.py`)

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-4) |
| Scheduler | Cosine Annealing with Warmup |
| Batch size | 16 (effective 32 with grad accumulation) |
| Epochs | 100 (early stopping patience=15) |
| Loss | Weighted Cross-Entropy |
| Augmentation | HorizontalFlip, ColorJitter, Affine, GaussianBlur, Grayscale, Erasing |
| Regularization | Dropout 0.3 (transformer), 0.6 (classifier) |

---

## Workflow & Control Flow

### Training Pipeline

```mermaid
flowchart TD
    A[Raw EEG .set Files] --> B[Load with MNE-Python]
    B --> C[Preprocess: Bandpass, Notch, Normalize]
    C --> D[Window Segmentation: 5s segments]
    D --> E[Generate CWT Scalograms]
    E --> F[Create PyTorch Dataset + DataLoader]
    F --> G[Train: AdamW + Cosine LR + AMP]
    G --> H{Early Stopping?}
    H -->|No| G
    H -->|Yes| I[Save Best Checkpoint]
    I --> J[Evaluate on Test Set]
    J --> K[Confusion Matrix, F1, Cohen's Kappa]
```

### Inference Pipeline (Streamlit App)

```mermaid
flowchart TD
    A[User uploads .set file] --> B[Preprocess: same pipeline as training]
    B --> C[Segment into 5s windows]
    C --> D[Convert each segment to CWT scalogram]
    D --> E[Run inference on each scalogram]
    E --> F[Average probabilities across segments]
    F --> G[Display prediction + confidence]
    G --> H{User enables Grad-CAM?}
    H -->|Yes| I[Generate Grad-CAM overlay]
    I --> J[Show discriminative regions]
    H -->|No| K[Done]
```

---

## Results

| Metric | Value |
|--------|-------|
| Validation Accuracy | 72.3% |
| Validation Loss | 0.45 |
| Best Validation F1 (Macro) | 0.7697 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| AD (Alzheimer's) | — | — | — | 36 |
| FTD (Frontotemporal) | — | — | — | 23 |
| CN (Control) | — | — | — | 29 |

> Update the table above after running `python scripts/evaluate.py`.

### Key Optimizations for Constrained Hardware
- **Automatic Mixed Precision (AMP)** — 1.5x speedup on RTX 3050
- **Gradient accumulation** — effective batch size 32 with 16 in memory
- **Weighted Random Sampler** — handles class imbalance (AD:1.0, CN:1.24, FTD:1.57)
- **Subject-wise splitting** — `StratifiedGroupKFold` prevents data leakage across subjects

---

## Configuration

All hyperparameters are centralized in `src/config.py`:

```python
# EEG Processing
eeg_config = EEGConfig(
    sampling_rate=500,
    n_channels=19,
    window_duration=5.0,
    overlap=0.0,
    low_freq=0.5,
    high_freq=45.0,
    notch_freq=50.0,
)

# Model
model_config = ModelConfig(
    num_classes=3,
    dropout_transformer=0.3,
    dropout_classifier=0.6,
    n_heads=12,
    n_transformer_layers=4,
)
```

Override via CLI arguments in `scripts/train.py`:

```bash
python scripts/train.py --epochs 100 --batch_size 16 --lr 1e-4 --grad_accum 2
```

---

## Installation & Setup

### Prerequisites

| Tool | Minimum Version | Check Command |
|---|---|---|
| Python | 3.11 | `python --version` |
| Conda | Latest | `conda --version` |
| GPU (recommended) | NVIDIA with CUDA 11.8+ | `nvidia-smi` |

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/rohith-kumar-l/alzheimer-eeg-classifier.git
cd alzheimer-eeg-classifier

# 2. Create conda environment
conda create -n myenv python=3.11
conda activate myenv

# 3. Install PyTorch (GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 4. Install dependencies
pip install -r requirements.txt

# 5. Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## Usage Guide

### 1. Download Dataset

```bash
# Option A: DataLad (recommended)
pip install datalad
datalad install https://github.com/OpenNeuroDatasets/ds004504.git

# Option B: OpenNeuro web interface
# https://openneuro.org/datasets/ds004504
```

Place at: `dataset/participants.tsv` and `dataset/derivatives/sub-XXX/eeg/`

### 2. Generate Scalograms

```bash
python scripts/generate_scalograms.py
```

Output: `outputs/scalograms/` (13,236 PNGs + metadata.csv)

### 3. Train the Model

```bash
python scripts/train.py --epochs 100 --batch_size 16 --lr 1e-4
```

Checkpoints saved to `outputs/checkpoints/best_model.pth`

### 4. Evaluate

```bash
python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pth
```

### 5. Cross-Validation

```bash
python scripts/cross_validation.py --n_folds 5 --epochs 50
```

### 6. Launch Web App

```bash
streamlit run app/app.py
```

Opens at `http://localhost:8501`

---

## Dataset

| Property | Value |
|----------|-------|
| Source | [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504) |
| Subjects | 88 total |
| AD (Alzheimer's Disease) | 36 subjects |
| FTD (Frontotemporal Dementia) | 23 subjects |
| CN (Cognitively Normal) | 29 subjects |
| EEG Channels | 19 (standard 10-20 montage) |
| Sampling Rate | 500 Hz |
| Recording Duration | ~10 minutes per subject |
| Condition | Eyes-closed resting-state |
| Total Scalograms | 13,236 (after segmentation) |

### Class Distribution

```mermaid
pie title Training Samples per Class
    "AD (Alzheimer's)" : 4320
    "CN (Control)" : 3480
    "FTD (Frontotemporal)" : 2760
```

---

## Model Architecture

### AlzheimerNet (`src/models/hybrid_model.py`)

```
Input (3, 224, 224)
    │
    ▼
EfficientNet-B3 (pretrained, frozen first 60% layers)
    │ (1536, 7, 7)
    ▼
CBAM Attention
    ├── Channel Attention (MLP: 1536 -> 384 -> 1536)
    └── Spatial Attention (Conv: 1x7x7 -> 1x1x1)
    │ (1536, 7, 7)
    ▼
Reshape -> (49, 1536)  [7x7 spatial positions as tokens]
    │
    ▼
Transformer Encoder (4 layers, 12 heads, FFN dim=2048)
    │ (49, 1536)
    ▼
Global Average Pooling -> (1536,)
    │
    ▼
Dropout (0.6)
    │
    ▼
Linear (1536 -> 3)
    │
    ▼
Softmax -> [AD_prob, FTD_prob, CN_prob]
```

### Parameter Count

| Component | Parameters |
|-----------|-----------|
| EfficientNet-B3 | ~10.7M (partially frozen) |
| CBAM | ~0.01M |
| Transformer Encoder | ~7.1M |
| Classification Head | ~0.005M |
| **Total** | **~17.8M** |

---

## Explainability (Grad-CAM)

The Grad-CAM implementation highlights which time-frequency regions in the scalogram most influenced the model's prediction:

| Class | Expected Discriminative Regions |
|-------|--------------------------------|
| AD | Theta (4–8 Hz) power increases in temporal channels |
| FTD | Alpha (8–13 Hz) suppression in frontal regions |
| CN | Normal alpha rhythm preservation |

Grad-CAM is accessible via the Streamlit app (checkbox "Generate Grad-CAM explanation") or programmatically:

```python
from src.evaluation.gradcam import GradCAM, get_target_layer, overlay_cam_on_image

target_layer = get_target_layer(model)
grad_cam = GradCAM(model, target_layer)
cam = grad_cam.generate_cam(tensor, target_class=0)  # 0=AD, 1=FTD, 2=CN
```

---

## Deployment

### Streamlit Community Cloud (Free)

1. Push code to GitHub
2. Go to https://share.streamlit.io
3. Sign in with GitHub
4. Deploy your repo (main branch, `app/app.py`)
5. Model auto-downloads from Hugging Face Hub on first load

### Hugging Face Spaces

```yaml
# In README.md (already configured)
---
title: AlzheimerNet EEG Classifier
sdk: streamlit
sdk_version: 1.40.1
app_file: app/app.py
pinned: false
---
```

### Docker

```bash
docker build -t alzheimernet .
docker run -p 8501:8501 alzheimernet
```

---

## Known Limitations & Future Work

### Current Limitations

- **Moderate accuracy (72.3%)** — limited by small dataset (88 subjects); larger datasets expected to improve performance significantly
- **Class imbalance** — FTD has 38% fewer samples than AD; weighted loss helps but doesn't fully resolve
- **Single-dataset validation** — generalizability to other EEG systems/montages not yet tested
- **No MRI fusion** — purely EEG-based; multi-modal (EEG + MRI) could improve accuracy

### Planned Improvements

- [ ] Train on larger multi-site EEG datasets
- [ ] Add MRI-based classification branch for multi-modal fusion
- [ ] Implement subject-wise cross-validation with test-set isolation
- [ ] Add attention visualization for Transformer layers
- [ ] Support real-time EEG streaming classification
- [ ] Export model to ONNX/TorchScript for faster inference

---

## References

1. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for CNNs. *ICML*.
2. Woo, S., et al. (2018). CBAM: Convolutional Block Attention Module. *ECCV*.
3. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks. *ICCV*.
4. Dosovitskiy, A., et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition. *ICLR*.
5. Miltiadous, A., et al. (2023). Dataset of EEG Recordings from Subjects with Alzheimer's Disease, FTD and CN. *OpenNeuro ds004504*.

---

## License

This project is released under the **MIT License**.

You are free to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of this software, subject to inclusion of the original copyright notice. The software is provided "as is" without warranty of any kind.
