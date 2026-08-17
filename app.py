import streamlit as st
import sqlite3
import pandas as pd
from ultralytics import YOLO
import cv2
import numpy as np
import os
from PIL import Image
import datetime

# --- DATABASE SETUP ---
DB_PATH = "database.sqlite"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME,
            image_name TEXT,
            prediction_summary TEXT,
            confidence REAL
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(image_name, summary, confidence):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO predictions (timestamp, image_name, prediction_summary, confidence) VALUES (?, ?, ?, ?)",
              (datetime.datetime.now(), image_name, summary, confidence))
    conn.commit()
    conn.close()

init_db()

# --- MODEL SETUP ---
@st.cache_resource
def load_model():
    # If a trained model exists, use it, otherwise fallback to base YOLOv3 for demonstration
    model_path = "runs/detect/train/weights/best.pt" 
    if os.path.exists(model_path):
        return YOLO(model_path)
    else:
        st.sidebar.warning("⚠️ Trained model (best.pt) not found. Loading base YOLOv3 model. Please run train.py first for actual dental disease detection.")
        return YOLO("yolov3u.pt") 

model = load_model()

# --- UI SETUP ---
st.set_page_config(page_title="Dental Diagnosis CNN", layout="wide")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home Page", "Disease Prediction", "Training History & Report", "Confusion Matrix"])

if page == "Home Page":
    st.title("Automated Dental Diagnosis System")
    st.markdown("""
    Welcome to the automated dental diagnosis platform. This system utilizes a Convolutional Neural Network (YOLOv3) 
    to analyze panoramic X-rays for early disease detection and personalized treatment planning.
    
    **Features:**
    * **Disease Prediction:** Upload panoramic X-rays for instant segmentation and detection.
    * **Training History:** View model progression over epochs.
    * **Confusion Matrix:** Assess model alignment with expert diagnoses.
    """)
    st.info("Navigate using the sidebar to get started.")

elif page == "Disease Prediction":
    st.title("Disease Prediction & Teeth Segmentation")
    st.write("Upload a panoramic dental X-ray image to identify dental issues like cavities, cysts, and periodontal disease.")
    
    uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_container_width=True)
        
        if st.button("Run CNN Analysis"):
            with st.spinner('Analyzing...'):
                # Convert PIL image to OpenCV format
                img_array = np.array(image)
                # If image has an alpha channel, convert to RGB
                if img_array.shape[-1] == 4:
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
                
                # Run YOLO inference
                results = model(img_array)
                
                # Plot results
                res_plotted = results[0].plot()
                st.image(res_plotted, caption='CNN Detection Results', use_container_width=True)
                
                # Extract prediction summary
                boxes = results[0].boxes
                if len(boxes) > 0:
                    summary = f"Detected {len(boxes)} regions of interest."
                    conf = float(boxes.conf.mean().cpu().numpy())
                    st.success(f"{summary} (Average Confidence: {conf:.2%})")
                    log_prediction(uploaded_file.name, summary, conf)
                else:
                    st.warning("No dental issues detected by the model.")
                    log_prediction(uploaded_file.name, "No detections", 0.0)

elif page == "Training History & Report":
    st.title("Training History & Database Report")
    st.write("This tab displays historical predictions logged in our SQLite database, exactly as specified in the system architecture.")
    
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY timestamp DESC", conn)
    conn.close()
    
    st.dataframe(df, use_container_width=True)

elif page == "Confusion Matrix":
    st.title("Model Validation: Confusion Matrix")
    st.write("Displays the confusion matrix generated during model evaluation on the test set.")
    
    cm_path = "runs/detect/train/confusion_matrix.png"
    if os.path.exists(cm_path):
        st.image(cm_path, caption="YOLOv3 Confusion Matrix", use_container_width=True)
    else:
        st.info("Confusion matrix not generated yet. Please train and validate the model first.")
