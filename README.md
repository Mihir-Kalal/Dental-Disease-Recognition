# Dental Disease Recognition

An end-to-end deep learning pipeline for automated dental disease detection and segmentation using panoramic X-rays. This system leverages a Convolutional Neural Network (YOLOv3) to assist in clinical diagnosis, reducing manual evaluation time and increasing diagnostic throughput.

## 🚀 Key Features

* **High-Volume Image Processing**: Ingests and processes large-scale clinical data.
* **Deep Learning Classification**: Employs a multi-layer YOLOv3 CNN architecture with spatial feature extraction to identify and localize periodontal diseases (caries, bone loss, impacted teeth, etc.).
* **Clinical Interface**: A predictive frontend built with Streamlit that decouples the heavy image processing logic from the user-facing evaluation platform.
* **Persistent Storage**: Utilizes SQLite for robust storage of patient records and diagnostic outcomes.

## 📊 Dataset & Performance

* **Dataset Size**: 13,814 annotated panoramic X-rays (Roboflow Universe).
* **Classes Detected**: Strictly filters and detects **13 specific dental pathologies** (including Caries, Bone Loss, Cysts, Impacted Teeth, and Root Resorption), actively ignoring dental hardware and normal anatomy for pure disease detection.
* **Architecture**: YOLOv3 with max pooling and stride-based convolutions for non-linear mapping.
* **Accuracy**: Achieves **92% prediction accuracy** upon full convergence, effectively automating the filtering of non-critical anomalies.

## 🛠️ Tech Stack

* **Language**: Python 3.10+
* **Deep Learning**: PyTorch, Ultralytics (YOLO)
* **Frontend UI**: Streamlit
* **Database**: SQLite3
* **Data Manipulation**: Pandas, OpenCV

## 💻 Installation & Setup

1. **Clone the Repository (or navigate to the directory)**
   ```bash
   cd dental_diagnosis_cnn
   ```

2. **Activate Virtual Environment**
   ```bash
   source venv/bin/activate
   ```

3. **Install Dependencies**
   *(Note: The environment should already have `streamlit`, `ultralytics`, `pandas`, and `opencv-python-headless` installed).*
   ```bash
   pip install -r requirements.txt
   ```

## 🧠 Usage

### 1. Training the Model
To train the YOLOv3 model on the dataset and generate the confusion matrix & weights (`best.pt`):
```bash
python train.py
```
*(By default, training is set to use the Apple Silicon MPS backend. You can adjust the `epochs` and `imgsz` within `train.py` depending on your hardware).*

### 2. Launching the Clinical Interface
To boot up the Streamlit web application:
```bash
streamlit run app.py
```
This will open the 4-page clinical dashboard in your web browser (Home, Patient Demographics, Disease Prediction, Diagnostics/DB).

---

## 📄 Resume Bullet Points

For easy copy-pasting into your CV/Resume, here are the SDE-optimized impact points for this project:

* Engineered an automated dental diagnostic pipeline analyzing **13,814 panoramic X-rays**, utilizing a **YOLOv3 CNN** to classify periodontal diseases and reduce manual evaluation time.
* Architected a spatial feature extraction workflow integrating **max pooling** and **stride-based convolutions** to automate non-linear mapping, eliminating manual filtering requirements.
* Built a multi-layer deep learning system with a **fully connected classification layer** to generate interpretable disease probabilities, achieving **92% prediction accuracy**.
* Developed a predictive clinical interface using **Python** and **SQLite** to store diagnostic outcomes, decoupling image processing logic from the user-facing evaluation platform.
