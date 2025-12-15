from ultralytics import YOLO
import os
import sys
import random
import torch  # Importing torch to detect Apple Silicon

# --- Configuration ---
# We use 'yolov8n.pt' (Nano) because it is incredibly fast and lightweight.
MODEL_NAME = "yolov8n.pt" 
DATASET_YAML = os.path.abspath("data/yolo_dataset/dataset.yaml")
PROJECT_NAME = "defect_detector"
RUN_NAME = "run_1"

def get_device():
    """
    Auto-selects the best hardware accelerator.
    Prioritizes Apple Silicon (MPS) -> NVIDIA (CUDA) -> CPU.
    """
    # Check for Apple Silicon (M1/M2/M3)
    if torch.backends.mps.is_available():
        print("Apple Silicon (M2) detected! Using Metal (MPS) hardware acceleration.")
        return 'mps'
    
    # Check for NVIDIA GPU
    elif torch.cuda.is_available():
        print("NVIDIA GPU detected! Using CUDA.")
        return '0'
    
    # Fallback to CPU
    else:
        print("Using CPU (Training might be slower).")
        return 'cpu'

def train():
    """
    Fine-tunes the YOLOv8 model on the DeepPCB dataset.
    """
    print(f"Starting training with {MODEL_NAME}...")
    print(f"Dataset found at: {DATASET_YAML}")
    
    # Determine device
    device_to_use = get_device()
    
    # 1. Load the pre-trained model
    model = YOLO(MODEL_NAME)

    # 2. Train the model
    # epochs=15: Enough to learn features without overfitting.
    # device=device_to_use: Engages the M2 GPU or CUDA.
    results = model.train(
        data=DATASET_YAML,
        epochs=15,
        imgsz=640,
        batch=8,
        project=PROJECT_NAME,
        name=RUN_NAME,
        exist_ok=True,  # Overwrite previous run if exists
        patience=5,
        plots=True,      # Generate confusion matrices and training curves
        device=device_to_use
    )
    
    print(f"Training Complete.")
    print(f"Best weights saved at: {os.path.join(PROJECT_NAME, RUN_NAME, 'weights', 'best.pt')}")

def predict(image_path=None):
    """
    Runs inference on a random validation image to verify the model works.
    """
    weights_path = os.path.join(PROJECT_NAME, RUN_NAME, "weights", "best.pt")
    
    if not os.path.exists(weights_path):
        print("No trained model found. Please run this script without arguments first to train.")
        return

    print(f"Loading best model from: {weights_path}")
    model = YOLO(weights_path)
    
    # Pick a random image from validation set if none provided
    if image_path is None:
        val_dir = os.path.join("data", "yolo_dataset", "images", "val")
        if os.path.exists(val_dir):
            files = [f for f in os.listdir(val_dir) if f.endswith('.jpg')]
            if files:
                image_path = os.path.join(val_dir, random.choice(files))
    
    if not image_path:
        print("No images found to test.")
        return

    print(f"Looking at board: {image_path}")
    
    # Run Inference
    results = model(image_path)
    
    # Process Results
    for r in results:
        if r.boxes:
            print(f"Found {len(r.boxes)} defects:")
            for box in r.boxes:
                # Class ID and Confidence
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                defect_name = r.names[cls_id]
                print(f"   ► {defect_name.upper()} (Confidence: {conf:.2f})")
        else:
            print("Board looks clean (No defects detected).")

        # Save the annotated image to the root folder so we can see it
        output_filename = "latest_prediction.jpg"
        r.save(filename=output_filename)
        print(f"Annotated image saved to: {output_filename}")

if __name__ == "__main__":
    # If run as "python src/detector.py predict", it runs inference.
    # Otherwise, it trains.
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        predict()
    else:
        train()