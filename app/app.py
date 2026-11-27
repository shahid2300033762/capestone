import os
import sys
import json
import time
from datetime import datetime

# Add project root to Python module search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np
import streamlit as st
from PIL import Image

from src.config import load_config
from src.utils import load_json, ensure_dirs
from src.predict import predict_image

# Set Streamlit page configuration
st.set_page_config(
    page_title="RetinaGuard AI - Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #e0e6ed;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #1e2640 0%, #0d1b2a 100%);
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #2d3748;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        margin-bottom: 25px;
    }
    
    .main-title {
        color: #4ea8de;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
    }
    
    .sub-title {
        color: #a0aec0;
        font-size: 1.1rem;
        margin-top: 5px;
    }
    
    .severity-card {
        background: #1a202c;
        border-radius: 10px;
        padding: 16px;
        border-left: 5px solid #4ea8de;
        margin-bottom: 12px;
    }
    
    .card-0 { border-left-color: #2b6cb0; }
    .card-1 { border-left-color: #319795; }
    .card-2 { border-left-color: #d69e2e; }
    .card-3 { border-left-color: #dd6b20; }
    .card-4 { border-left-color: #e53e3e; }
    
    .pred-box {
        background: #171923;
        border: 2px solid #3182ce;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
    }
    
    .pred-class {
        font-size: 2rem;
        font-weight: 800;
        color: #63b3ed;
    }

    .pred-conf {
        font-size: 1.3rem;
        font-weight: 600;
        color: #9ae6b4;
    }
    
    .disclaimer-box {
        background-color: #2a1a1a;
        border: 1px solid #742a2a;
        border-radius: 8px;
        padding: 14px;
        color: #feb2b2;
        font-size: 0.9rem;
        margin-top: 25px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

MEDICAL_DISCLAIMER_TEXT = """This system is an educational and research prototype and is not a medical diagnostic device. Predictions should not be used for clinical diagnosis or treatment decisions. Please consult a qualified eye-care professional for medical evaluation."""

HISTORY_FILE = os.path.join("outputs", "prediction_history.json")

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history(entry):
    history = load_history()
    history.insert(0, entry)
    history = history[:50]
    ensure_dirs(["outputs"])
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)

def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)

@st.cache_resource
def get_app_config():
    return load_config()

cfg = get_app_config()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/color/96/000000/eye-checked.png", width=70)
st.sidebar.title("RetinaGuard AI")
st.sidebar.markdown("**Diabetic Retinopathy Classifier**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🔍 Predict", "📊 Model Performance", "📁 Dataset Information", "📜 Prediction History", "ℹ️ About"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.info("🔬 **Research Prototype**\nEfficientNet-B0 + PyTorch + Grad-CAM Explainability")

# Header section
st.markdown("""
<div class="main-header">
    <div class="main-title">👁️ RetinaGuard AI</div>
    <div class="sub-title">AI-Based Diabetic Retinopathy Detection & Explainable AI Severity Classification</div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# PAGE 1: HOME
# ==============================================================================
if page == "🏠 Home":
    st.subheader("Welcome to RetinaGuard AI")
    st.markdown("""
    RetinaGuard AI is an academic deep learning framework designed to analyze **color retinal fundus images** 
    and automatically categorize Diabetic Retinopathy (DR) into five international clinical severity stages:
    """)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown("""
        <div class="severity-card card-0">
            <h4>Stage 0</h4>
            <h3>No DR</h3>
            <p>No microaneurysms or retinal lesions detected.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="severity-card card-1">
            <h4>Stage 1</h4>
            <h3>Mild</h3>
            <p>Microaneurysms only present in small regions.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="severity-card card-2">
            <h4>Stage 2</h4>
            <h3>Moderate</h3>
            <p>More than microaneurysms but less than severe.</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="severity-card card-3">
            <h4>Stage 3</h4>
            <h3>Severe</h3>
            <p>Substantial retinal hemorrhages or venous beading.</p>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown("""
        <div class="severity-card card-4">
            <h4>Stage 4</h4>
            <h3>Proliferative</h3>
            <p>Neovascularization or vitreous hemorrhage.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 🧠 Technical Pipeline")
        st.markdown("""
        - **Primary Backbone**: `EfficientNet-B0` (Pretrained on ImageNet)
        - **Baseline Architecture**: `ResNet18` for empirical benchmarking
        - **Class Imbalance Strategy**: Training-set Weighted Cross-Entropy Loss
        - **Explainability Engine**: PyTorch Grad-CAM (Gradient-weighted Class Activation Mapping)
        - **Input Resolution**: 224 × 224 RGB Retinal Fundus Images
        """)

    with col_b:
        st.markdown("### 🎯 Key System Highlights")
        st.markdown("""
        - **Zero Data Leakage**: Stratified 70/15/15 split with completely isolated test set and perceptual image-hash verification.
        - **Empirical Authenticity**: All performance metrics and plots are generated dynamically from live evaluation outputs.
        - **Visual Interpretability**: Grad-CAM visual heatmaps highlight regional feature activation.
        """)

    st.markdown(f"""
    <div class="disclaimer-box">
        ⚠️ <strong>Medical & Research Disclaimer:</strong><br>
        {MEDICAL_DISCLAIMER_TEXT}
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# PAGE 2: PREDICT
# ==============================================================================
elif page == "🔍 Predict":
    st.subheader("Single Retinal Fundus Image Prediction")
    st.write("Upload a color retinal fundus image (JPG, JPEG, PNG) to validate image structure and receive 5-class DR severity classification.")

    # Explicit Medical Disclaimer Banner on Predict Page
    st.markdown(f"""
    <div class="disclaimer-box">
        ⚠️ <strong>Medical & Research Disclaimer:</strong><br>
        {MEDICAL_DISCLAIMER_TEXT}
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Choose a Retinal Fundus Image...", type=["jpg", "jpeg", "png"])

    model_path = os.path.join(cfg.output_dirs["models"], "best_model.pth")

    if not os.path.exists(model_path):
        st.warning("⚠️ **Model Checkpoint Warning:** `best_model.pth` was not found. Please run model training first before testing single image predictions.")

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            
            col_img, col_res = st.columns([1, 1.2])

            with col_img:
                st.image(image, caption=f"Uploaded File: {uploaded_file.name}", use_container_width=True)

            with col_res:
                if st.button("🚀 Analyze Retinal Image", use_container_width=True):
                    with st.spinner("Stage 1: Running Fundus Image Quality & Structural Validation Gate..."):
                        start_t = time.time()
                        res = predict_image(image, model_path=model_path, generate_gradcam=True)
                        proc_time = time.time() - start_t

                    if res.get("status") in ["INVALID_INPUT", "ERROR"]:
                        st.error("### ⚠️ Invalid Input Image")
                        st.markdown(f"""
                        <div style="background-color: #2b1d1d; border-left: 5px solid #e53e3e; padding: 16px; border-radius: 8px; margin-bottom: 15px;">
                            <h4 style="color: #fc8181; margin: 0 0 8px 0;">Validation Gate Result: Prediction Blocked</h4>
                            <p style="color: #e2e8f0; font-size: 0.95rem; margin: 0 0 10px 0;">
                                <strong>Reason:</strong> {res.get('message', 'Non-retinal image detected.')}
                            </p>
                            <p style="color: #a0aec0; font-size: 0.85rem; margin: 0;">
                                <em>RetinaGuard AI did not generate a DR severity prediction because the uploaded image does not meet the structural criteria of a color retinal fundus eye photograph.</em>
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                        st.info("""
                        📌 **Supported Input Requirement:**
                        - Please upload **color retinal fundus photographs** captured via an ophthalmoscope or fundus camera.
                        - Unrelated images (handwritten notes, textbook pages, facial photos, screenshots, documents) are strictly blocked to preserve diagnostic integrity.
                        """)
                    else:
                        st.success("✓ **Stage 1 Validation Passed:** Valid Retinal Fundus Photograph Confirmed.")

                        pred_class = res["predicted_class"]
                        conf = res["confidence"]
                        probs = res["probabilities"]

                        st.markdown(f"""
                        <div class="pred-box">
                            <div>Predicted Severity Category</div>
                            <div class="pred-class">{pred_class}</div>
                            <div class="pred-conf">Model Confidence: {conf*100:.2f}%</div>
                            <div style="color: #a0aec0; font-size: 0.85rem; margin-top: 5px;">Inference Time: {proc_time:.2f}s</div>
                        </div>
                        """, unsafe_allow_html=True)

                        st.caption("ℹ️ *These probabilities represent the model's output distribution and are not clinically calibrated probabilities.*")

                        # Class probabilities chart
                        st.markdown("#### Predicted Class Probabilities Distribution")
                        prob_df = pd.DataFrame({
                            "Class": list(probs.keys()),
                            "Predicted Probability (%)": [v * 100 for v in probs.values()]
                        })
                        st.bar_chart(prob_df.set_index("Class"))

                        save_history({
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "filename": uploaded_file.name,
                            "predicted_class": pred_class,
                            "confidence": f"{conf*100:.2f}%"
                        })

                        # Grad-CAM Display
                        if res["gradcam_overlay"] is not None:
                            st.markdown("---")
                            st.markdown("### 🧠 Explainable AI (Grad-CAM Visual)")
                            st.caption("Grad-CAM highlights image regions that contributed most strongly to the model's prediction.")

                            gc_col1, gc_col2, gc_col3 = st.columns(3)
                            with gc_col1:
                                st.image(res["original_rgb"], caption=f"Input Image ({cfg.image_size}x{cfg.image_size})", use_container_width=True)
                            with gc_col2:
                                st.image(res["gradcam_heatmap"], caption="Grad-CAM Activation Heatmap", use_container_width=True)
                            with gc_col3:
                                st.image(res["gradcam_overlay"], caption="Overlaid Heatmap", use_container_width=True)

        except Exception as e:
            st.error(f"Error processing uploaded image: {e}")


# ==============================================================================
# PAGE 3: MODEL PERFORMANCE
# ==============================================================================
elif page == "📊 Model Performance":
    st.subheader("Model Evaluation & Metrics")
    st.write("All metrics shown below are dynamically loaded from live model training & test set evaluation artifacts.")

    metrics_path = os.path.join(cfg.output_dirs["outputs"], "test_metrics.json")
    per_class_path = os.path.join(cfg.output_dirs["outputs"], "per_class_metrics.csv")
    cm_path = os.path.join(cfg.output_dirs["outputs"], "confusion_matrix.png")
    roc_path = os.path.join(cfg.output_dirs["plots"], "roc_curves.png")
    comp_path = os.path.join(cfg.output_dirs["outputs"], "model_comparison.csv")

    if not os.path.exists(metrics_path):
        st.info("Evaluation results are not available yet.")
    else:
        test_metrics = load_json(metrics_path)
        overall = test_metrics["overall_metrics"]

        # KPI Metrics Cards
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        kpi1.metric("Overall Accuracy", f"{overall['accuracy']*100:.2f}%")
        kpi2.metric("Macro Precision", f"{overall['macro_precision']*100:.2f}%")
        kpi3.metric("Macro Sensitivity", f"{overall['macro_recall']*100:.2f}%")
        kpi4.metric("Macro F1-Score", f"{overall['macro_f1']*100:.2f}%")
        kpi5.metric("Macro ROC-AUC", f"{overall['macro_roc_auc']:.4f}" if overall.get('macro_roc_auc') else "N/A")

        st.markdown("---")

        # Detailed Per-Class Table with Sensitivity & Specificity
        st.markdown("### 📋 Per-Class Metrics (Sensitivity, Specificity, Precision, F1)")
        if os.path.exists(per_class_path):
            pc_df = pd.read_csv(per_class_path)
            st.dataframe(pc_df, use_container_width=True)
        else:
            pc_df = pd.DataFrame(test_metrics["per_class_metrics"])
            st.dataframe(pc_df, use_container_width=True)

        st.markdown("---")

        col_m1, col_m2 = st.columns(2)

        with col_m1:
            st.markdown("### 🧩 Confusion Matrix")
            if os.path.exists(cm_path):
                st.image(cm_path, use_container_width=True)
            else:
                st.write("Confusion matrix plot not available.")

        with col_m2:
            st.markdown("### 📈 Multiclass ROC Curves")
            if os.path.exists(roc_path):
                st.image(roc_path, use_container_width=True)
            else:
                st.write("ROC curves plot not available.")

        st.markdown("---")
        st.markdown("### 📊 Model Architecture Comparison")
        if os.path.exists(comp_path):
            comp_df = pd.read_csv(comp_path)
            st.dataframe(comp_df, use_container_width=True)
            comp_img = os.path.join(cfg.output_dirs["outputs"], "model_comparison.png")
            if os.path.exists(comp_img):
                st.image(comp_img, use_container_width=True)
        else:
            st.info("Model comparison results are not available yet.")

# ==============================================================================
# PAGE 4: DATASET INFORMATION
# ==============================================================================
elif page == "📁 Dataset Information":
    st.subheader("APTOS 2019 Dataset Overview")

    report_path = os.path.join(cfg.output_dirs["outputs"], "dataset_report.json")
    leakage_path = os.path.join(cfg.output_dirs["outputs"], "leakage_report.json")

    if not os.path.exists(report_path):
        st.info("Evaluation results are not available yet.")
    else:
        report = load_json(report_path)

        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        col_d1.metric("Total CSV Records", f"{report['total_csv_records']:,}")
        col_d2.metric("Images Matched", f"{report['matched_valid_images']:,}")
        col_d3.metric("Missing Images", f"{report['missing_images']}")
        col_d4.metric("Resolution", report['image_dimensions'])

        if os.path.exists(leakage_path):
            l_rep = load_json(leakage_path)
            st.success(f"🔒 **Data Integrity Verification:** {l_rep['summary_message']}")

        st.markdown("---")

        st.markdown("### 📊 Class Distribution & EDA Artifacts")
        eda1, eda2 = st.columns(2)

        dist_img = os.path.join(cfg.output_dirs["eda"], "class_distribution.png")
        sample_img = os.path.join(cfg.output_dirs["eda"], "sample_images.png")

        with eda1:
            if os.path.exists(dist_img):
                st.image(dist_img, caption="Dataset Class Imbalance Distribution", use_container_width=True)

        with eda2:
            if os.path.exists(sample_img):
                st.image(sample_img, caption="Random Samples from Each DR Class", use_container_width=True)

# ==============================================================================
# PAGE 5: PREDICTION HISTORY
# ==============================================================================
elif page == "📜 Prediction History":
    st.subheader("Local Prediction History Log")

    history = load_history()
    if history:
        st.write(f"Showing last {len(history)} local image predictions:")
        hist_df = pd.DataFrame(history)
        st.dataframe(hist_df, use_container_width=True)

        if st.button("🗑️ Clear History Log"):
            clear_history()
            st.experimental_rerun()
    else:
        st.info("No prediction history recorded yet. Use the 'Predict' page to analyze retinal images.")

# ==============================================================================
# PAGE 6: ABOUT
# ==============================================================================
elif page == "ℹ️ About":
    st.subheader("About RetinaGuard AI")

    st.markdown(f"""
    ### Project Overview
    **RetinaGuard AI** is an academic research prototype built for automated detection and severity classification of Diabetic Retinopathy (DR). 
    Diabetic Retinopathy is one of the leading causes of preventable blindness worldwide. Early identification through AI-assisted screening helps enable timely medical intervention.

    ### Methodology & Key Features
    1. **Transfer Learning**: EfficientNet-B0 pretrained on ImageNet feature representations.
    2. **Class-Imbalance Handling**: Weighted Cross-Entropy Loss mathematically derived strictly from the training set.
    3. **Explainable AI (XAI)**: PyTorch Grad-CAM visualizations to provide model transparency.
    4. **Rigorous Evaluation**: Isolated 70/15/15 stratified dataset split with zero ID and perceptual image-hash data leakage.

    ### Technology Stack
    - **Deep Learning Framework**: PyTorch, Torchvision
    - **Model Architectures**: EfficientNet-B0, ResNet18
    - **Explainability**: PyTorch Grad-CAM
    - **Web Framework**: Streamlit
    - **Data & Plotting**: Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn

    ---
    <div class="disclaimer-box">
        ⚠️ <strong>Medical & Research Disclaimer:</strong><br>
        {MEDICAL_DISCLAIMER_TEXT}
    </div>
    """, unsafe_allow_html=True)
