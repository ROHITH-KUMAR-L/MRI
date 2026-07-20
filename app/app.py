"""
Streamlit Web Application for Alzheimer's Disease Classification from EEG.

Run with:
    streamlit run app/app.py
"""

import sys
import tempfile
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io

# Add project root to path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(APP_DIR))

from model_loader import (
    load_trained_model, preprocess_uploaded_eeg,
    segment_to_pil, predict_from_segments, generate_explanation,
    CLASS_NAMES, CLASS_SHORT
)

# ─────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EEG Alzheimer's Classifier",
    page_icon="EEG",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1d2e, #252840);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #3a3d5c;
        text-align: center;
    }
    .prediction-card {
        background: linear-gradient(135deg, #1e3a5f, #2563eb30);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid #3b82f6;
        text-align: center;
    }
    .title-gradient {
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────────────────────
st.sidebar.markdown("## AlzheimerNet")
st.sidebar.markdown("*EEG-based dementia classification*")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["Home", "Classify EEG", "Batch Analysis", "About"],
    label_visibility="collapsed"
)

# Load model (cached)
model, device = load_trained_model()
st.sidebar.success(f"Model loaded ({'GPU' if device == 'cuda' else 'CPU'})")

# ─────────────────────────────────────────────────────────────
# Home Page
# ─────────────────────────────────────────────────────────────
if "Home" in page:
    st.markdown('<h1 class="title-gradient">Alzheimer\'s Disease EEG Classifier</h1>', unsafe_allow_html=True)
    st.markdown("### Hybrid EfficientNet-B3 + CBAM + Transformer Architecture")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2 style='color:#60a5fa;'>88</h2>
            <p style='color:#94a3b8;'>Subjects in Dataset</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2 style='color:#a78bfa;'>3</h2>
            <p style='color:#94a3b8;'>Classes (AD / FTD / CN)</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2 style='color:#34d399;'>224×224</h2>
            <p style='color:#94a3b8;'>Scalogram Image Size</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Model Architecture")
    st.markdown("""
    The model processes EEG data through a multi-stage pipeline:

    1. **EEG Preprocessing** -> Bandpass filter (0.5–45 Hz) -> Notch filter -> Windowing (5s segments)
    2. **CWT Scalogram** -> Morlet wavelet transform -> 224×224 RGB image
    3. **EfficientNet-B3** -> Extracts spatial features (1536 channels, 7×7 feature maps)
    4. **CBAM Attention** -> Channel + Spatial attention refinement
    5. **Transformer Encoder** -> 4-layer self-attention for global context
    6. **Classifier** -> Global Average Pooling -> Dropout -> Linear -> Softmax
    """)

    st.subheader("Dataset Statistics")
    data = {
        'Class': ['AD (Alzheimer\'s)', 'FTD (Frontotemporal)', 'CN (Control)'],
        'Subjects': [36, 23, 29],
        'Windows (~)': [4320, 2760, 3480]
    }
    import pandas as pd
    st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────
# Classify EEG Page
# ─────────────────────────────────────────────────────────────
elif "Classify" in page:
    st.title("Classify EEG Recording")
    st.markdown("Upload a preprocessed `.set` (EEGLAB) file to classify brain condition.")

    uploaded_file = st.file_uploader(
        "Upload EEG File (.set)",
        type=['set'],
        help="EEGLAB .set format EEG file with 19 channels"
    )

    col_params, col_preview = st.columns([1, 2])

    with col_params:
        st.subheader("Settings")
        max_segments = st.slider("Max segments to analyze", 1, 50, 10)
        show_gradcam = st.checkbox("Generate Grad-CAM explanation", value=True)
        show_individual = st.checkbox("Show per-segment predictions", value=False)

    if uploaded_file is not None:
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.set', delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        with st.spinner("Preprocessing EEG signal..."):
            try:
                segments = preprocess_uploaded_eeg(tmp_path)
                segments = segments[:max_segments]
                st.success(f"Preprocessed: {len(segments)} segments extracted")
            except Exception as e:
                st.error(f"Preprocessing failed: {e}")
                st.stop()

        # Show sample scalogram
        with col_preview:
            st.subheader("Sample Scalogram")
            sample_img = segment_to_pil(segments[0])
            st.image(sample_img, caption="CWT Scalogram (first segment)", use_container_width=True)

        # Prediction
        with st.spinner("Running classification..."):
            result = predict_from_segments(model, segments, device)

        # Display result
        pred = result['prediction']
        confidence = result['confidence']
        avg_probs = result['avg_probs']

        pred_colors = {'AD': '#ef4444', 'FTD': '#f97316', 'CN': '#22c55e'}
        color = pred_colors.get(pred, '#60a5fa')

        st.markdown("---")
        st.subheader("Prediction Result")

        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.markdown(f"""
            <div class="prediction-card" style='border-color:{color};'>
                <h2 style='color:{color}; font-size: 3rem;'>{pred}</h2>
                <p style='color:#94a3b8; font-size: 1.1rem;'>{CLASS_NAMES[CLASS_SHORT.index(pred)]}</p>
                <h3 style='color:{color};'>{confidence*100:.1f}%</h3>
                <p style='color:#94a3b8;'>Confidence</p>
                <p style='color:#64748b; font-size: 0.85rem;'>{result['n_segments']} segments analyzed</p>
            </div>""", unsafe_allow_html=True)

        with res_col2:
            st.subheader("Class Probabilities")
            for cls in CLASS_SHORT:
                prob = avg_probs[cls]
                st.write(f"**{cls}**")
                st.progress(float(prob), text=f"{prob*100:.1f}%")

        # Per-segment predictions
        if show_individual and result['per_segment_probs']:
            st.subheader("Per-Segment Probabilities")
            import pandas as pd
            df = pd.DataFrame(result['per_segment_probs'])
            df.index = [f"Segment {i+1}" for i in range(len(df))]
            st.dataframe(df.style.highlight_max(axis=1, color='#2563eb33'), use_container_width=True)

        # Grad-CAM
        if show_gradcam:
            st.subheader("Grad-CAM Explanation")
            with st.spinner("Generating Grad-CAM visualization..."):
                try:
                    sample_img = segment_to_pil(segments[0])
                    cam, overlay = generate_explanation(
                        model, sample_img, device,
                        target_class=CLASS_SHORT.index(pred)
                    )
                    cam_col1, cam_col2 = st.columns(2)
                    with cam_col1:
                        st.image(sample_img, caption="Original Scalogram", use_container_width=True)
                    with cam_col2:
                        st.image(overlay, caption="Grad-CAM Overlay (discriminative regions)", use_container_width=True)
                    st.info("Warm colors indicate regions most important for the prediction.")
                except Exception as e:
                    st.warning(f"Grad-CAM failed: {e}")

# ─────────────────────────────────────────────────────────────
# Batch Analysis Page
# ─────────────────────────────────────────────────────────────
elif "Batch" in page:
    st.title("Batch Analysis")
    st.markdown("Upload multiple `.set` files and download a CSV summary of predictions.")

    uploaded_files = st.file_uploader(
        "Upload Multiple EEG Files (.set)",
        type=['set'],
        accept_multiple_files=True
    )

    max_segs = st.slider("Max segments per file", 1, 20, 5)

    if uploaded_files and st.button("Run Batch Classification", type="primary"):
        import pandas as pd
        results_list = []

        progress = st.progress(0)
        status = st.empty()

        for idx, f in enumerate(uploaded_files):
            status.text(f"Processing {f.name} ({idx+1}/{len(uploaded_files)})...")
            with tempfile.NamedTemporaryFile(suffix='.set', delete=False) as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            try:
                segments = preprocess_uploaded_eeg(tmp_path)[:max_segs]
                result = predict_from_segments(model, segments, device)
                results_list.append({
                    'filename': f.name,
                    'prediction': result['prediction'],
                    'confidence': f"{result['confidence']*100:.1f}%",
                    'n_segments': result['n_segments'],
                    **{f'{cls}_prob': f"{result['avg_probs'][cls]*100:.1f}%" for cls in CLASS_SHORT}
                })
            except Exception as e:
                results_list.append({
                    'filename': f.name, 'prediction': 'ERROR',
                    'confidence': str(e), 'n_segments': 0,
                    **{f'{cls}_prob': 'N/A' for cls in CLASS_SHORT}
                })
            progress.progress((idx + 1) / len(uploaded_files))

        status.success(f"Processed {len(uploaded_files)} files")
        df = pd.DataFrame(results_list)
        st.dataframe(df, use_container_width=True)

        csv_bytes = df.to_csv(index=False).encode()
        st.download_button(
            "Download Results CSV",
            data=csv_bytes,
            file_name="batch_predictions.csv",
            mime="text/csv"
        )

# ─────────────────────────────────────────────────────────────
# About Page
# ─────────────────────────────────────────────────────────────
else:
    st.title("About")
    st.markdown("""
    ## Alzheimer's Disease Classification from EEG

    This application uses a **Hybrid Deep Learning Model** trained on resting-state EEG data 
    from the [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504) dataset to classify:

    | Class | Description |
    |-------|-------------|
    | **AD** | Alzheimer's Disease |
    | **FTD** | Frontotemporal Dementia |
    | **CN** | Cognitively Normal Control |

    ---
    ## Methodology

    ### Data Pipeline
    1. **EEG Recording** - 19-channel resting state EEG (10-20 montage)
    2. **Preprocessing** - Bandpass 0.5–45 Hz, Notch 50 Hz, 5s windows
    3. **CWT Scalogram** - Continuous Wavelet Transform -> 224×224 RGB image

    ### Model Architecture
    - **EfficientNet-B3** CNN backbone (ImageNet pre-trained)
    - **CBAM** Convolutional Block Attention Module
    - **Transformer Encoder** (4 layers, 12 heads)
    - **Mixed Precision Training** (AMP) for RTX 3050 efficiency

    ### Explainability
    - **Grad-CAM** highlights discriminative time-frequency regions

    ---
    ## Dataset
    - **88 subjects**: 36 AD, 23 FTD, 29 CN
    - **Source**: OpenNeuro ds004504
    - **Channels**: 19 (standard 10-20 montage)
    - **Sampling**: 500 Hz

    ---
    ## References
    - Selvaraju et al. (2017) - Grad-CAM
    - Woo et al. (2018) - CBAM
    - Tan & Le (2019) - EfficientNet
    - Dosovitskiy et al. (2021) - Vision Transformer
    """)
