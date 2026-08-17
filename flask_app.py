import os
import cv2
from flask import Flask, request, render_template, url_for
from ultralytics import YOLO

app = Flask(__name__)
# Move uploads into static folder so the browser can load them directly
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

import glob

# Find the latest trained model dynamically (train, train2, train3, etc.)
list_of_files = glob.glob('runs/detect/train*/weights/best.pt')
if list_of_files:
    model_path = max(list_of_files, key=os.path.getctime)
else:
    model_path = "yolov3u.pt"
    
print(f"Loading model from: {model_path}")
model = YOLO(model_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file uploaded"
        file = request.files['file']
        if file.filename == '':
            return "No selected file"
            
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        # IDs for actual diseases (ignoring hardware like wires, implants, etc.)
        disease_class_ids = [0, 1, 3, 5, 7, 9, 10, 13, 15, 16, 20, 21, 23]
        
        # Run YOLO inference but STRICTLY filter for only disease classes
        results = model(filepath, classes=disease_class_ids)
        
        # Save the image with bounding boxes drawn on it
        output_filename = "result_" + file.filename
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        res_plotted = results[0].plot()
        cv2.imwrite(output_path, res_plotted)
        
        # Extract detected diseases
        detected_classes = set()
        for box in results[0].boxes:
            class_id = int(box.cls[0].item())
            class_name = results[0].names[class_id]
            detected_classes.add(class_name)
            
        detected_list = list(detected_classes) if detected_classes else ["No diseases detected (Healthy)"]
        
        # Render the template again, passing the data back to the frontend
        return render_template('index.html', result_image=output_filename, diseases=detected_list)
        
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
