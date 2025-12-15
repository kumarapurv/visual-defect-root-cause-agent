import os
import sys
import json
import cv2
import warnings
from datetime import datetime

# Add the project root to sys.path so we can import modules properly
sys.path.append(os.getcwd())

# Suppress warnings for clean output
warnings.filterwarnings("ignore")

from ultralytics import YOLO
try:
    from src.vector_store import get_retriever
except ImportError:
    # Fallback if running directly from src folder
    sys.path.append(os.path.join(os.getcwd(), 'src'))
    from vector_store import get_retriever

# --- Configuration ---
# Path to your BEST trained weights (automatically found from previous step)
MODEL_PATH = "defect_detector/run_1/weights/best.pt"
OUTPUT_DIR = "reports"

class DefectAgent:
    def __init__(self):
        print("Initializing Defect Agent...")
        
        # 1. Load the "Eye" (YOLO)
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Could not find trained model at {MODEL_PATH}. Did you run detector.py?")
        print(f"Loading Vision Model: {MODEL_PATH}...")
        self.vision_model = YOLO(MODEL_PATH)
        
        # 2. Load the "Memory" (RAG Retriever)
        print("Connecting to Knowledge Base...")
        self.memory = get_retriever()
        print("Agent Ready.")

    def parse_sop_text(self, text):
        """
        Helper to parse the raw text from the manual into structured fields.
        Expects format like: "Description: ... Root Cause: ... Recommended Action: ..."
        """
        sop_data = {
            "root_cause": "Consult Manual",
            "action": "Investigate"
        }
        
        # Simple string parsing (Robust enough for our generated manual)
        if "Root Cause:" in text:
            try:
                part = text.split("Root Cause:")[1]
                sop_data["root_cause"] = part.split("Recommended Action:")[0].strip()
            except IndexError:
                pass
                
        if "Recommended Action:" in text:
            try:
                sop_data["action"] = text.split("Recommended Action:")[1].split("\n")[0].strip()
            except IndexError:
                pass
                
        return sop_data

    def analyze_image(self, image_path):
        """
        The main pipeline: Image -> Detect -> Retrieve -> Report
        """
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            return

        print(f"\nAnalyzing: {image_path}")
        
        # --- Stage 1: Detection (The Eye) ---
        results = self.vision_model(image_path, verbose=False)
        result = results[0] # Get first image result
        
        detections = []
        
        # Prepare output image
        img = cv2.imread(image_path)
        
        if not result.boxes:
            print("Clean Board. No defects found.")
            return None

        print(f"Found {len(result.boxes)} anomalies.")
        
        for box in result.boxes:
            # Get Defect Details
            cls_id = int(box.cls[0])
            defect_name = result.names[cls_id] # e.g., "mousebite"
            confidence = float(box.conf[0])
            
            # Draw on Image (Red Box)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"{defect_name.upper()}", (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # --- Stage 2: Retrieval (The Memory) ---
            # Query the Vector DB using the defect name
            # LangChain 0.2.0+ uses invoke
            retrieved_docs = self.memory.invoke(defect_name)
            
            context_text = ""
            sop_info = {}
            
            if retrieved_docs:
                context_text = retrieved_docs[0].page_content
                sop_info = self.parse_sop_text(context_text)
                print(f"Retrieved SOP for '{defect_name}': {sop_info.get('action')[:40]}...")

            # --- Stage 3: Synthesis (The Report) ---
            detection_entry = {
                "defect_type": defect_name,
                "confidence": round(confidence, 4),
                "location": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "analysis": {
                    "possible_root_cause": sop_info.get("root_cause", "Unknown"),
                    "recommended_action": sop_info.get("action", "Manual Inspection Required"),
                    "reference_source": "IPC_Standard_SOP.pdf"
                }
            }
            detections.append(detection_entry)

        # Final JSON Object
        final_report = {
            "report_id": f"RPT-{int(datetime.now().timestamp())}",
            "timestamp": datetime.now().isoformat(),
            "image_source": image_path,
            "total_defects": len(detections),
            "detections": detections
        }

        # Save Report
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        json_path = os.path.join(OUTPUT_DIR, "analysis_report.json")
        img_out_path = os.path.join(OUTPUT_DIR, "analyzed_pcb.jpg")
        
        with open(json_path, 'w') as f:
            json.dump(final_report, f, indent=2)
            
        cv2.imwrite(img_out_path, img)
        
        print(f"\n Analysis Complete!")
        print(f" JSON Report: {json_path}")
        print(f" Annotated Image: {img_out_path}")
        
        # Print a preview of the JSON for the user to see
        print("\n--- JSON Output Preview ---")
        print(json.dumps(final_report, indent=2))
        print("---------------------------")

if __name__ == "__main__":
    agent = DefectAgent()
    
    # Pick a random image to test
    import random
    val_dir = "data/yolo_dataset/images/val"
    if os.path.exists(val_dir):
        test_images = [os.path.join(val_dir, f) for f in os.listdir(val_dir) if f.endswith(".jpg")]
        if test_images:
            random_img = random.choice(test_images)
            agent.analyze_image(random_img)
        else:
            print("No validation images found.")
    else:
        print("Validation directory not found.")