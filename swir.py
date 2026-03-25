import cv2
import os
import torch
import numpy as np
from spandrel import ModelLoader

# ══════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════
INPUT_FOLDER   = 'Cropped_Tags'       # Blurry images wala folder
OUTPUT_FOLDER  = 'AI_Enhanced_128'    # Final sharp images yahan save hongi
# Model file ka naam (Jo aap ne download ki hai)
MODEL_PATH     = "swir.pth" 
# ══════════════════════════════════════════════════════════

def enhance_with_swinir():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    # 1. Device Check
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Using device: {device}")

    # 2. Model Load
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file '{MODEL_PATH}' not found!")
        print("Please download the SwinIR model (.pth file) and place it here.")
        return

    print("⏳ Loading SwinIR Model...")
    try:
        model = ModelLoader().load_from_file(MODEL_PATH)
        model.to(device)
        model.eval()
        print("✅ Model Loaded!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    files = os.listdir(INPUT_FOLDER)
    print(f"🔍 Enhancing {len(files)} images...")

    for img_name in files:
        path = os.path.join(INPUT_FOLDER, img_name)
        img = cv2.imread(path)
        if img is None: continue

        # 3. Pre-processing (Image to Tensor)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device)

        # 4. SwinIR Inference (Upscale)
        with torch.no_grad():
            output_tensor = model(img_tensor)

        # 5. Post-processing (Tensor to Image)
        output_tensor = output_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output_img = np.clip(output_tensor * 255, 0, 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)

        # 6. Downsampling (Wapas 128x128 karna)
        # Ye step image ko sharpen karta hai
        final_img = cv2.resize(output_bgr, (64, 64), interpolation=cv2.INTER_AREA)

        # Save
        save_path = os.path.join(OUTPUT_FOLDER, img_name)
        cv2.imwrite(save_path, final_img)
        print(f"   ✅ Enhanced: {img_name}")

    print(f"\n✅ Done! All images are sharp 128x128 in '{OUTPUT_FOLDER}'")

if __name__ == "__main__":
    enhance_with_swinir()