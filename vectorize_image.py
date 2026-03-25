import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np
import cv2
import json
import shutil

# ══════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════
REFERENCE_FOLDER = r'C:\Users\Yolo1\PDF-Extract-Kit\augmented_symbols_db'       # 360 symbols wala folder
CROPPED_FOLDER   = 'Cropped_Tags'           # Crop images wala folder
ORIGINAL_FOLDER  = r'C:\Users\Yolo1\PDF-Extract-Kit\assets\demo\converted_images' # Original full images
JSON_FILE        = 'raw_detections.json'    # Coordinates wali file

# Output Folders
MATCHED_CROPS_FOLDER = 'Matched_Symbols'    # Yahan match hui crops save hongi
ANNOTATED_IMAGES_FOLDER = 'Annotated_Pages' # Yihin full images with boxes save hongi

MATCH_THRESHOLD = 0.75 # 75% se zyada similarity honi chahiye
# ══════════════════════════════════════════════════════════

# 1. Setup Folders
if os.path.exists(MATCHED_CROPS_FOLDER): shutil.rmtree(MATCHED_CROPS_FOLDER)
os.makedirs(MATCHED_CROPS_FOLDER)

if os.path.exists(ANNOTATED_IMAGES_FOLDER): shutil.rmtree(ANNOTATED_IMAGES_FOLDER)
os.makedirs(ANNOTATED_IMAGES_FOLDER)

# 2. Load Model
print("⏳ Loading Model...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model = nn.Sequential(*list(model.children())[:-1])
model.eval()

# Normalization & Transform
preprocess = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_embedding(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = preprocess(img).unsqueeze(0)
        with torch.no_grad():
            vector = model(img_tensor)
        return vector.squeeze().numpy()
    except: return None

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# 3. Build Reference Database (Vectors)
print("📂 Building Reference Database...")
database = {}
for f in os.listdir(REFERENCE_FOLDER):
    vec = get_embedding(os.path.join(REFERENCE_FOLDER, f))
    if vec is not None: database[f] = vec
print(f"✅ Database Ready: {len(database)} references.\n")

# 4. Load JSON Data (Coordinates)
if not os.path.exists(JSON_FILE):
    print(f"❌ Error: {JSON_FILE} not found!")
    exit()
    
with open(JSON_FILE, 'r') as f:
    all_pages_data = json.load(f)

# 5. Processing Loop
print("🔍 Processing Pages and Matching...")

total_matches = 0

for page_data in all_pages_data:
    img_name = page_data['image_name']
    original_path = os.path.join(ORIGINAL_FOLDER, img_name)
    
    # Check if original image exists
    if not os.path.exists(original_path):
        continue

    # Load Full Image for annotation
    full_img = cv2.imread(original_path)
    if full_img is None: continue
    
    # Resize to match JSON coordinates (Logic from your previous script)
    target_w = page_data['image_width']
    target_h = page_data['image_height']
    full_img_resized = cv2.resize(full_img, (target_w, target_h))
    
    detections = page_data['detections']
    
    for idx, det in enumerate(detections):
        # Construct Crop Filename (Same logic used in cropping)
        # Format: ClassName_ImgName_Index.png
        class_name = det['class'].replace(" ", "_").replace("/", "-")
        base_img_name = os.path.splitext(img_name)[0]
        crop_filename = f"{class_name}_{base_img_name}_{idx}.png"
        
        crop_path = os.path.join(CROPPED_FOLDER, crop_filename)
        
        if not os.path.exists(crop_path):
            continue

        # Get Embedding of Crop
        crop_vec = get_embedding(crop_path)
        if crop_vec is None: continue

        # Match with Database
        best_match_name = None
        best_score = 0.0
        
        for ref_name, ref_vec in database.items():
            score = cosine_similarity(crop_vec, ref_vec)
            if score > best_score:
                best_score = score
                best_match_name = ref_name

        # If Match Found
        if best_score >= MATCH_THRESHOLD:
            total_matches += 1
            
            # A. Save Crop to Matched Folder
            dest_path = os.path.join(MATCHED_CROPS_FOLDER, crop_filename)
            shutil.copy(crop_path, dest_path)
            
            # B. Draw Box on Full Image
            cx, cy, w, h = det['x'], det['y'], det['w'], det['h']
            x1 = int(cx - w/2)
            y1 = int(cy - h/2)
            x2 = int(cx + w/2)
            y2 = int(cy + h/2)
            
            # Draw Green Box
            cv2.rectangle(full_img_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Put Text (Reference Name)
            label_text = f"{best_match_name} ({best_score:.2f})"
            cv2.putText(full_img_resized, label_text, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # Save Annotated Full Image
    save_annotated_path = os.path.join(ANNOTATED_IMAGES_FOLDER, f"annotated_{img_name}")
    cv2.imwrite(save_annotated_path, full_img_resized)
    print(f"   ✅ Saved annotated image: annotated_{img_name}")

print("\n" + "═" * 50)
print(f"✅ PROCESS COMPLETE!")
print(f"📊 Total Matches Found: {total_matches}")
print(f"📁 Matched Crops Saved in: '{MATCHED_CROPS_FOLDER}'")
print(f"🖼️ Annotated Pages Saved in: '{ANNOTATED_IMAGES_FOLDER}'")
print("═" * 50)