from ultralytics import YOLO
import os

# Ensure the dataset yaml file exists (from Kaggle/Roboflow)
# You should update 'data.yaml' with the actual path if it's nested
data_yaml_path = "data.yaml"

if not os.path.exists(data_yaml_path):
    print("ERROR: data.yaml not found! Please download the Kaggle/Roboflow dataset into this directory first.")
else:
    # Initialize YOLOv3 model (as per the report)
    model = YOLO("yolov3u.pt")  # yolov3u is Ultralytics' updated PyTorch YOLOv3
    
    print("Starting training on the dataset...")
    
    # Train the model
    # Adjust epochs and batch size depending on your Mac's capabilities
    results = model.train(data=data_yaml_path, epochs=1, imgsz=640, batch=4, device='mps')
    
    print("Training complete! The best model is saved at 'runs/detect/train/weights/best.pt'")
    print("The confusion matrix and training curves are saved in 'runs/detect/train/'.")
