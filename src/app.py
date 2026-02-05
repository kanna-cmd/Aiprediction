import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import joblib
import os
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing import image
from PIL import Image

# Import our modules
# Ensure src is in python path if running from root
import sys
sys.path.append(os.path.abspath('src'))
from grad_cam import get_cam_model, generate_heatmap, overlay_heatmap
from report_generator import create_pdf_report

# Page Config
st.set_page_config(page_title="Pneumonia Detection AI", page_icon="🫁", layout="wide")

# CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #4A90E2;
        text-align: center;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .pneumonia {
        background-color: #ffebee;
        color: #c62828;
    }
    .normal {
        background-color: #e8f5e9;
        color: #2e7d32;
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3063/3063176.png", width=100)
    st.title("Doctor Dashboard")
    st.info("Explainable AI Based Pneumonia Detection System")
    st.markdown("---")
    st.write("**Model:** EfficientNetB0 + SVM")
    st.write("**Explainability:** Grad-CAM")
    st.write("**Status:** Production Ready 🟢")

# --- MAIN LAYOUT ---
st.markdown('<div class="main-header">🫁 Pneumonia Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload a Chest X-Ray for instant AI-assisted diagnosis</div>', unsafe_allow_html=True)
st.write("")

# Load Models (Cached)
@st.cache_resource
def load_models():
    # Load Feature Extractor (EfficientNetB3)
    cam_model = get_cam_model('efficientnetb3')
    
    models_dir = "models"
    
    # Load Artifacts
    try:
        scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
        pca = joblib.load(os.path.join(models_dir, "pca.pkl"))
        svm_model = joblib.load(os.path.join(models_dir, "best_svm_rbf.pkl")) # New name
    except FileNotFoundError:
        st.warning("⚠️ Advanced models not found. Running in 'Demo/Fallback' mode or please run `train_model_advanced.py`.")
        return None, None, None, None
        
    return cam_model, scaler, pca, svm_model

cam_model, scaler, pca, svm_model = load_models()

# Logic to handle prediction
def predict_and_explain(img_array, cam_model, scaler, pca, svm_model):
    # 1. Preprocess
    # Img array should be (300, 300, 3) for B3 or resized here
    if img_array.shape[:2] != (300, 300):
         img_resized = cv2.resize(img_array, (300, 300))
    else:
         img_resized = img_array
         
    img_expanded = np.expand_dims(img_resized, axis=0)
    img_preprocessed = preprocess_input(img_expanded)
    
    # 2. Extract Features (Spatial)
    # Shape: (1, 10, 10, 1536)
    spatial_features = cam_model.predict(img_preprocessed)
    
    # Global Average Pooling for Vector
    # Mean over spatial dims -> (1, 1536)
    feature_vector = np.mean(spatial_features, axis=(1, 2))
    
    # 3. Scale & PCA
    scaled_vector = scaler.transform(feature_vector)
    pca_vector = pca.transform(scaled_vector)
    
    # 4. Predict
    prediction_idx = svm_model.predict(pca_vector)[0]
    
    # Confidence
    if hasattr(svm_model, "predict_proba"):
        probs = svm_model.predict_proba(pca_vector)[0]
        confidence_score = probs[prediction_idx] # Direct probability
    else:
        # Fallback for decision_function
        dist = svm_model.decision_function(pca_vector)[0]
        probability = 1 / (1 + np.exp(-dist))
        confidence_score = probability if prediction_idx == 1 else 1 - probability

        
    class_names = ["NORMAL", "PNEUMONIA"]
    result_class = class_names[prediction_idx]
    
    # 5. Generate Heatmap
    heatmap = generate_heatmap(img_preprocessed, cam_model, svm_model, target_size=(img_array.shape[1], img_array.shape[0]))
    
    return result_class, confidence_score, heatmap

# File Uploader
uploaded_file = st.file_uploader("Choose a Chest X-Ray...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and cam_model and svm_model:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Patient X-Ray")
        image_pil = Image.open(uploaded_file).convert('RGB')
        # Display original
        st.image(image_pil, caption="Uploaded Image", use_container_width=True)
        img_array = np.array(image_pil)
        
    with st.spinner("Analyzing with EfficientNetB3 + PCA + SVM..."):
        result, confidence, heatmap = predict_and_explain(img_array, cam_model, scaler, pca, svm_model)
        
    with col2:
        st.subheader("AI Diagnosis")
        
        # Display Result Card
        card_class = "pneumonia" if result == "PNEUMONIA" else "normal"
        st.markdown(f"""
        <div class="result-card {card_class}">
            <h2>{result}</h2>
            <p>Confidence: {confidence*100:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.write("")
        st.subheader("Explainable Heatmap")
        
        # Overlay heatmap
        overlay_img = overlay_heatmap(img_array, heatmap)
        st.image(overlay_img, caption="Grad-CAM Visualization (Red = Suspicious)", use_container_width=True)
        
    # Report Generation Section
    st.markdown("---")
    st.subheader("📄 Medical Report")
    
    col3, col4 = st.columns([1, 1])
    with col3:
        patient_name = st.text_input("Enter Patient Name/ID", value="Anonymous")
    
    with col4:
        st.write("")
        st.write("") # Spacing
        if st.button("Generate PDF Report"):
            # Save temporary images for report
            temp_orig = "temp_orig.jpg"
            temp_heat = "temp_heat.jpg"
            image_pil.save(temp_orig)
            cv2.imwrite(temp_heat, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
            
            pdf_buffer = create_pdf_report(patient_name, result, confidence*100, temp_orig, temp_heat)
            
            st.download_button(
                label="Download Report ⬇️",
                data=pdf_buffer,
                file_name=f"Report_{patient_name}_{result}.pdf",
                mime="application/pdf"
            )
            
            # Cleanup
            if os.path.exists(temp_orig): os.remove(temp_orig)
            if os.path.exists(temp_heat): os.remove(temp_heat)

elif uploaded_file is None:
    st.info("Please upload an X-ray image to start.")
