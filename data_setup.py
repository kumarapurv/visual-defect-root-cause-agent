import os
import shutil
import random
import requests
import zipfile
from pathlib import Path

# --- Configuration ---
DATA_ROOT = Path("data")
YOLO_DIR = DATA_ROOT / "yolo_dataset"
REPO_URL = "https://github.com/tangsanli5201/DeepPCB/archive/refs/heads/master.zip"

def download_data():
    """Downloads and extracts the dataset if it's missing."""
    print("Data not found. Downloading DeepPCB dataset...")
    DATA_ROOT.mkdir(exist_ok=True, parents=True)
    
    # Stream download the zip
    zip_path = DATA_ROOT / "deeppcb.zip"
    try:
        r = requests.get(REPO_URL, stream=True)
        with open(zip_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1024):
                if chunk: f.write(chunk)
    except Exception as e:
        print(f"Download failed: {e}")
        return False
            
    print("📦 Extracting...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_ROOT)
    except zipfile.BadZipFile:
        print("Error: The downloaded zip file is corrupted.")
        return False
    
    # Cleanup zip
    if zip_path.exists():
        os.remove(zip_path)
    
    print("Download and extraction complete.")
    return True

def find_pcb_data_dir(start_path):
    """Recursively search for the PCBData folder."""
    if not start_path.exists():
        return None
    for path in start_path.rglob("PCBData"):
        if path.is_dir():
            return path
    return None

def fix_and_convert():
    print(f"Current Working Directory: {os.getcwd()}")
    print(f"Searching for PCBData in: {DATA_ROOT.absolute()}")
    
    source_dir = find_pcb_data_dir(DATA_ROOT)
    
    if not source_dir:
        print(f"Could not find 'PCBData' folder.")
        success = download_data()
        if success:
            source_dir = find_pcb_data_dir(DATA_ROOT)
    
    if not source_dir:
        print("Critical Error: Could not find or download the dataset.")
        return

    print(f"Found source data at: {source_dir}")

    # Find all test images
    image_files = sorted(list(source_dir.rglob("*_test.jpg")))
    
    if not image_files:
        print("Error: Found PCBData folder but it contains no *_test.jpg files.")
        return

    print(f"Found {len(image_files)} images. Starting conversion...")

    # Prepare YOLO Directories
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    
    for split in ['train', 'val']:
        (YOLO_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)

    random.seed(42)
    random.shuffle(image_files)
    split_idx = int(len(image_files) * 0.8)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]
    
    success_count = 0
    
    def process_files(file_list, split_name):
        nonlocal success_count
        first_failure_logged = False 

        for img_path in file_list:
            # base_name usually: 20085000 from 20085000_test.jpg
            base_name = img_path.name.replace("_test.jpg", "")
            
            # --- STRATEGY: Sibling "_not" folder ---
            # Structure: 
            #   images: .../group00041/00041/00041000_test.jpg
            #   labels: .../group00041/00041_not/00041000.txt
            
            parent_dir = img_path.parent # e.g. 00041
            grandparent_dir = parent_dir.parent # e.g. group00041
            
            # Construct the expected annotation folder name
            # It seems the pattern is [folder_name]_not
            ann_folder_name = f"{parent_dir.name}_not"
            ann_folder_path = grandparent_dir / ann_folder_name
            
            # Candidate path 1: Inside the sibling _not folder
            ann_path = ann_folder_path / f"{base_name}.txt"
            
            # Fallback 1: Maybe it is in the same folder?
            if not ann_path.exists():
                ann_path = img_path.parent / f"{base_name}.txt"
            
            # Fallback 2: Maybe it has _test suffix in the txt file?
            if not ann_path.exists():
                ann_path = img_path.parent / f"{base_name}_test.txt"

            if not ann_path.exists():
                # --- DEBUGGING BLOCK ---
                if not first_failure_logged:
                    print(f"\n DEBUG: Annotation not found for {img_path.name}")
                    print(f"   Expected location: {ann_folder_path / f'{base_name}.txt'}")
                    print(f"   Does annotation folder exist? {ann_folder_path.exists()}")
                    if ann_folder_path.exists():
                        print(f"   Files in annotation folder (first 5):")
                        try:
                            found_files = sorted([f.name for f in ann_folder_path.iterdir()])
                            for f in found_files[:5]:
                                print(f"     - {f}")
                        except Exception as e:
                            print(f"     (Could not list files: {e})")
                    else:
                         print(f"   SIBLING FOLDER '{ann_folder_name}' NOT FOUND in {grandparent_dir}")
                    print("-" * 40)
                    first_failure_logged = True
                
                print(f"Warning: Missing annotation for {img_path.name}, skipping.")
                continue
                
            # Copy Image
            shutil.copy(img_path, YOLO_DIR / 'images' / split_name / img_path.name)
            
            # Process Annotation
            img_h, img_w = 640, 640 
            yolo_lines = []
            
            with open(ann_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if not line: continue
                    
                    parts = line.replace(',', ' ').split()
                    
                    if len(parts) < 5: continue
                    
                    try:
                        x1, y1, x2, y2, cls_id = map(int, parts[:5])
                    except ValueError:
                        continue 

                    # YOLO classes: 0-5
                    cls_idx = cls_id - 1
                    
                    x1 = max(0, min(x1, img_w))
                    y1 = max(0, min(y1, img_h))
                    x2 = max(0, min(x2, img_w))
                    y2 = max(0, min(y2, img_h))

                    dw = 1. / img_w
                    dh = 1. / img_h
                    x_center = (x1 + x2) / 2.0
                    y_center = (y1 + y2) / 2.0
                    w = x2 - x1
                    h = y2 - y1
                    
                    x_center *= dw
                    w *= dw
                    y_center *= dh
                    h *= dh
                    
                    yolo_lines.append(f"{cls_idx} {x_center} {y_center} {w} {h}")
            
            label_out = YOLO_DIR / 'labels' / split_name / f"{base_name}_test.txt"
            with open(label_out, 'w') as f:
                f.write('\n'.join(yolo_lines))
            
            success_count += 1

    print("Processing Training Set...")
    process_files(train_files, 'train')
    print("Processing Validation Set...")
    process_files(val_files, 'val')
    
    yaml_content = f"""
path: {YOLO_DIR.absolute()}
train: images/train
val: images/val

nc: 6
names: ['open', 'short', 'mousebite', 'spur', 'copper', 'pin-hole']
    """
    
    with open(YOLO_DIR / "dataset.yaml", "w") as f:
        f.write(yaml_content)

    print(f"\nSuccess! Processed {success_count} images.")
    print(f"Data is ready at: {YOLO_DIR}")

if __name__ == "__main__":
    fix_and_convert()