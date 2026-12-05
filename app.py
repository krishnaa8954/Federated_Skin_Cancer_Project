import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt

from model import SkinCancerNet
from dataset import SKIN_CLASSES, get_transforms
from gradcam import GradCAM, overlay_heatmap
from train_federated import run_federated_simulation

st.set_page_config(
    page_title="FedXAI-Skin | Federated Explainable Skin Cancer Detection",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Federated Deep Learning for Explainable Skin Cancer Detection")
st.markdown("*Privacy-Preserving Collaborative AI (Federated Learning) + Visual Interpretability (Grad-CAM) — 60% Milestone Build*")
st.divider()

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SkinCancerNet(num_classes=7, pretrained=False).to(device)
    model_path = "models/global_skin_cancer_model.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        status = "Loaded Trained Federated Global Model (60% Milestone)"
    else:
        status = "Initialized Base Model (Run Federated Training in Tab 2 to update weights)"
    model.eval()
    return model, device, status

model, device, model_status = load_model()

with st.sidebar:
    st.header("System Architecture")
    st.info(f"**Model Status:** {model_status}")
    st.markdown("""
    **Core Modules:**
    1. **Backbone:** ResNet-18 CNN (7-Class)
    2. **Privacy:** FedAvg (Flower Framework)
    3. **Explainability:** Grad-CAM Heatmaps
    4. **Dataset Standard:** HAM10000 / ISIC (7 Classes)

    ---
    **60% Milestone Progress:**
    * End-to-end Streamlit UI & inference
    * Federated training & weight aggregation
    * Grad-CAM visual explanation pipeline
    * Preprocessing, augmentation & evaluation view
    """)

tab1, tab2, tab3 = st.tabs([
    "🔬 1. Skin Lesion Diagnosis & Grad-CAM",
    "🏥 2. Federated Learning Simulation (Multi-Hospital)",
    "📊 3. Architecture, Classes & 60% Evaluation"
])

with tab1:
    st.subheader("Upload Dermoscopic Skin Image for AI Classification & Visual Explanation")
    st.caption("Preprocessing pipeline: Resize (224x224) → Tensor Conversion & Normalization → ResNet-18 Inference → Grad-CAM Heatmap")

    col_up, col_demo = st.columns([2, 1])

    with col_up:
        uploaded_file = st.file_uploader("Upload JPG/PNG Dermoscopic Image", type=["jpg", "jpeg", "png"])
    with col_demo:
        st.markdown("**No image handy?**")
        use_sample = st.button("Generate Sample Lesion Image")

    input_image = None
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file).convert("RGB")
    elif use_sample or os.path.exists("data/sample_images/sample_lesion.jpg"):
        img_arr = np.ones((256, 256, 3), dtype=np.uint8)
        img_arr[:, :, 0], img_arr[:, :, 1], img_arr[:, :, 2] = 225, 185, 165
        y, x = np.ogrid[:256, :256]
        mask = ((x - 128)/48)**2 + ((y - 128)/38)**2 <= 1
        img_arr[mask] = [85, 42, 38]
        inner_mask = ((x - 135)/22)**2 + ((y - 122)/18)**2 <= 1
        img_arr[inner_mask] = [45, 20, 20]
        os.makedirs("data/sample_images", exist_ok=True)
        Image.fromarray(img_arr).save("data/sample_images/sample_lesion.jpg")
        input_image = Image.open("data/sample_images/sample_lesion.jpg").convert("RGB")

    if input_image is not None:
        train_tf, val_tf = get_transforms(224)
        tensor_img = val_tf(input_image).unsqueeze(0).to(device)

        grad_cam = GradCAM(model, model.get_target_layer())
        heatmap, pred_idx, confidence, all_probs = grad_cam.generate_heatmap(tensor_img)

        orig_np = np.array(input_image.resize((224, 224)))
        overlay_img, raw_heatmap = overlay_heatmap(orig_np, heatmap, alpha=0.45)

        short_code, full_name = SKIN_CLASSES[pred_idx]

        st.markdown("### Diagnostic Output")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Category", full_name)
        m2.metric("Confidence Score", f"{confidence*100:.2f}%")
        risk_level = "High Risk (Malignant)" if short_code in ['mel', 'bcc', 'akiec'] else "Low/Moderate Risk (Benign)"
        m3.metric("Clinical Triage Priority", risk_level)
        m4.metric("Top-2 Margin", f"{sorted(all_probs, reverse=True)[0]*100 - sorted(all_probs, reverse=True)[1]*100:.2f}%")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(orig_np, caption="1. Preprocessed Dermoscopic Image (224x224)", use_container_width=True)
        with c2:
            st.image(raw_heatmap, caption="2. Grad-CAM Activation Heatmap", use_container_width=True)
        with c3:
            st.image(overlay_img, caption="3. Explainable AI Overlay (Region of Interest)", use_container_width=True)

        st.markdown("### Multiclass Probability Distribution (7 Lesion Classes)")
        prob_df = pd.DataFrame({
            "Lesion Class": [f"{SKIN_CLASSES[i][1]} ({SKIN_CLASSES[i][0].upper()})" for i in range(7)],
            "Probability (%)": [round(float(all_probs[i]) * 100, 2) for i in range(7)]
        }).sort_values(by="Probability (%)", ascending=True)

        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.barh(prob_df["Lesion Class"], prob_df["Probability (%)"], color="#1f77b4")
        ax.set_xlabel("Confidence (%)")
        ax.set_xlim(0, 100)
        plt.tight_layout()
        st.pyplot(fig)

        st.warning("⚠️ **Disclaimer:** Research and clinical decision-support prototype only. Not a substitute for certified dermatological biopsy or medical diagnosis.")

with tab2:
    st.subheader("Privacy-Preserving Federated Training Across Multiple Hospitals")
    st.markdown("""
    In this workflow, **raw patient skin images never leave the local hospital nodes**.  
    Each hospital trains a local **ResNet-18** model on its local partition and sends only **model weight updates** to the Central Aggregation Server (**FedAvg**).
    """)

    col_p1, col_p2, col_p3 = st.columns(3)
    n_clients = col_p1.slider("Number of Hospital Nodes (Clients)", min_value=2, max_value=5, value=3)
    n_rounds = col_p2.slider("Federated Communication Rounds", min_value=1, max_value=10, value=4)
    l_epochs = col_p3.slider("Local Training Epochs per Round", min_value=1, max_value=5, value=2)

    weights_split = np.linspace(1.2, 0.8, n_clients)
    weights_split = np.round((weights_split / weights_split.sum()) * 100, 1)
    client_df = pd.DataFrame({
        "Hospital Node": [f"Hospital Client {i+1}" for i in range(n_clients)],
        "Local Data Share (%)": weights_split,
        "Data Privacy Mode": ["Local-Only (No Raw Transfer)" for _ in range(n_clients)],
        "Aggregation Strategy": ["FedAvg Weight Averaging" for _ in range(n_clients)]
    })
    st.markdown("#### Participating Hospital Nodes")
    st.dataframe(client_df, use_container_width=True)

    if st.button("🚀 Start Federated Learning Training Round"):
        with st.spinner("Training local hospital models & aggregating weights via FedAvg..."):
            history = run_federated_simulation(num_clients=n_clients, num_rounds=n_rounds, local_epochs=l_epochs)
            st.success("Federated Aggregation Complete! Global model saved to `models/global_skin_cancer_model.pth`.")
            hist_df = pd.DataFrame(history)
            st.dataframe(hist_df, use_container_width=True)

            fig2, ax2 = plt.subplots(figsize=(7.5, 3.2))
            ax2.plot(hist_df["round"], hist_df["accuracy"] * 100, marker='o', label="Global Accuracy (%)")
            ax2.plot(hist_df["round"], hist_df["f1"] * 100, marker='s', label="Weighted F1-Score (%)")
            ax2.set_xlabel("Communication Round")
            ax2.set_ylabel("Score (%)")
            ax2.set_title("Global Model Convergence Across Federated Rounds")
            ax2.legend()
            ax2.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig2)

with tab3:
    st.subheader("Centralized vs. Federated Learning Comparison")
    comp_data = pd.DataFrame({
        "Parameter": [
            "Data Privacy (Patient Images)",
            "Regulatory Compliance (HIPAA / GDPR)",
            "Network Bandwidth Usage",
            "Explainability Integration",
            "Multiclass Classification"
        ],
        "Traditional Centralized DL": [
            "High Risk (All images pooled in one server)",
            "Difficult (Requires raw data transfer agreements)",
            "Very High (Uploads gigabytes of raw images)",
            "Black-box predictions (Standard CNN)",
            "7 Classes (HAM10000 / ISIC)"
        ],
        "Proposed FedXAI System (Ours)": [
            "Preserved (Raw images stay at local hospitals)",
            "Compliant (Only model parameters shared)",
            "Low (Only weight tensors exchanged)",
            "Grad-CAM Visual Heatmaps for Clinicians",
            "7 Classes + Confidence & Triage Priority"
        ]
    })
    st.table(comp_data)

    st.subheader("Supported 7 Skin Lesion Classes (HAM10000 / ISIC Standard)")
    class_items = list(SKIN_CLASSES.values()) if isinstance(SKIN_CLASSES, dict) else list(SKIN_CLASSES)
    class_info = pd.DataFrame({
        "Code": [str(c[0]).upper() for c in class_items],
        "Condition Name": [str(c[1]) for c in class_items],
        "Triage Category": [
            "High Risk (Malignant)" if str(c[0]).lower() in ['mel', 'bcc', 'akiec'] else "Low/Moderate Risk (Benign)"
            for c in class_items
        ]
    })
    st.dataframe(class_info, use_container_width=True)

    st.subheader("60% Milestone Status & Remaining 40% Roadmap")
    st.markdown("""
- **Completed up to 60%:** ResNet-18 (7-class) model architecture, Flower (`flwr`) FedAvg training pipeline, Grad-CAM heatmap generation, multi-hospital simulation view, and Streamlit interactive dashboard.
- **Remaining (60% → 100%):** Full real-world HAM10000/ISIC dataset ingestion, Non-IID class imbalance handling, extended multi-epoch training & validation metrics (precision, recall, ROC-AUC, confusion matrix), and final project report/documentation.
    """)