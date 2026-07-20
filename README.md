
# Alzheimer's Disease Classification from Resting-State EEG

This repository provides an explainable hybrid deep learning workflow for classifying resting-state EEG recordings into:
- Alzheimer's Disease (AD)
- Frontotemporal Dementia (FTD)
- Cognitively Normal (CN)

The pipeline converts raw EEGLAB `.set` files into continuous wavelet transform (CWT) scalograms and trains a hybrid model that combines EfficientNet-B3, CBAM attention, and a Transformer encoder.

## Results

| Metric | Value |
|--------|-------|
| Validation Accuracy | 72.3% |
| Validation Loss | 0.45 |
| Best Validation F1 (Macro) | 0.7697 |

## Dataset Summary

- Subjects: 88
- Alzheimer's Disease (AD): 36
- Frontotemporal Dementia (FTD): 23
- Cognitively Normal (CN): 29
- EEG channels: 19 (10–20 system)
- Sampling rate: 500 Hz
- Recording duration: approximately 10 minutes per subject
- Condition: eyes-closed resting-state

## Architecture

The model architecture is built around a hybrid CNN-Transformer design with attention.

```mermaid
flowchart TD
    A[EEG Recording .set] --> B[Load with MNE-Python]
    B --> C[Preprocessing]
    C --> D[Window Segmentation 5s]
    D --> E[CWT Scalogram 224×224 RGB]
    E --> F[EfficientNet-B3 Backbone]
    F --> G[CBAM Attention Module]
    G --> H[Transformer Encoder]
    H --> I[Classification Head]
    I --> J[AD / FTD / CN Prediction]
```

---

## Workflow

```mermaid
flowchart TD
    R[Raw EEG Files] --> L[Load .set Files]
    L --> P[Bandpass 0.5–45 Hz, Notch Filter, Normalization]
    P --> S[Window Segmentation]
    S --> W[CWT Scalogram Generation]
    W --> M[EfficientNet-B3 Feature Extraction]
    M --> A[CBAM Attention]
    A --> T[Transformer Encoder]
    T --> C[Classification + Softmax]
    C --> V[Validation Metrics]
    V --> U[Streamlit Deployment]
```

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/<your-username>/alzheimer-eeg-classifier.git
cd alzheimer-eeg-classifier
conda create -n myenv python=3.11
conda activate myenv
pip install -r requirements.txt
```

### 2. Download Dataset

Download OpenNeuro ds004504:
```bash
# Install DataLad or use the OpenNeuro web interface
pip install datalad
datalad install https://github.com/OpenNeuroDatasets/ds004504.git
```

Place the dataset at:
```
dataset/
├── participants.tsv
└── derivatives/
    └── sub-001/
        └── eeg/
            └── sub-001_eeg.set
```

### 3. Generate Scalograms

```bash
python scripts/generate_scalograms.py
```

This generates CWT scalogram images and a `metadata.csv` to `outputs/scalograms/`.

### 4. Train the Model

```bash
python scripts/train.py \
    --epochs 100 \
    --batch_size 16 \
    --lr 1e-4 \
    --grad_accum 2
```

### 5. Evaluate

```bash
python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pth
```

### 6. Run 5-Fold Cross-Validation

```bash
python scripts/cross_validation.py --n_folds 5 --epochs 50
```

### 7. Launch Streamlit App

```bash
streamlit run app/app.py
```

---

## Project Structure

```
.
├── dataset/                    # EEG data (OpenNeuro ds004504)
├── src/
│   ├── config.py               # Centralized hyperparameters & paths
│   ├── data/
│   │   ├── eeg_loader.py       # EEG loading utilities
│   │   ├── preprocessing.py    # Preprocessing pipeline
│   │   ├── scalogram.py        # CWT scalogram generation (pywt)
│   │   ├── dataset.py          # PyTorch Dataset + DataLoaders
│   │   └── augmentation.py     # Training augmentations
│   ├── models/
│   │   ├── efficientnet_cbam.py # CBAM attention module
│   │   ├── transformer.py      # Transformer encoder
│   │   └── hybrid_model.py     # AlzheimerNet (full model)
│   ├── training/
│   │   ├── trainer.py          # Training loop (AMP, early stopping)
│   │   ├── losses.py           # Weighted cross-entropy
│   │   └── metrics.py          # Accuracy, F1, Cohen's κ
│   ├── evaluation/
│   │   ├── evaluate.py         # Metrics & visualizations
│   │   └── gradcam.py          # Grad-CAM explainability
│   └── utils/
│       ├── seed.py             # Reproducibility utilities
│       └── logging.py          # Consistent logging
├── scripts/
│   ├── generate_scalograms.py  # Batch CWT scalogram generation
│   ├── train.py                # Training script
│   ├── evaluate.py             # Evaluation script
│   └── cross_validation.py    # 5-fold stratified CV
├── app/
│   ├── app.py                  # Streamlit web application
│   └── model_loader.py        # Model loading & inference utilities
├── outputs/
│   ├── scalograms/             # Pre-computed scalogram PNGs + metadata.csv
│   ├── checkpoints/            # Model .pth files
│   ├── logs/                   # Training logs
│   └── results/               # Metrics, plots, Grad-CAM
├── Dockerfile                  # Docker deployment (Hugging Face Spaces)
├── requirements.txt
└── setup.py
```

---



Key optimizations for constrained hardware:
- **Automatic Mixed Precision (AMP)** via `torch.amp.autocast`
- **Gradient accumulation** (effective batch ×2)
- **Weighted Random Sampler** for class imbalance

---

## References

1. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for CNNs. *ICML*.
2. Woo, S., et al. (2018). CBAM: Convolutional Block Attention Module. *ECCV*.
3. Selvaraju, R. R., et al. (2017). Grad-CAM. *ICCV*.
4. Dosovitskiy, A., et al. (2021). An Image is Worth 16x16 Words. *ICLR*.
5. Miltiadous, A., et al. (2023). Dataset of EEG Recordings from Subjects with Alzheimer's Disease, FTD and CN. *OpenNeuro ds004504*.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
