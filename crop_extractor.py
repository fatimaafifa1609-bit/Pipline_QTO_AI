import cv2
import numpy as np
from PIL import Image
import os
from pathlib import Path
from basicsr.archs.rrdbnet_arch import RRDBNet          # Real-ESRGAN
from realesrgan import RealESRGANer


class IntelligentUpscaler:
    """
    Adaptive upscaler for tiny blueprint symbol crops.
    Selects upscaling method based on crop dimensions.
    """

    def __init__(self, config: dict):
        self.target_size = config['upscaling']['target_size']   # 224
        self.tiny_threshold = config['upscaling']['tiny_threshold']  # 32 px
        self.esrgan_model = self._load_realesrgan_anime()

    def _load_realesrgan_anime(self) -> RealESRGANer:
        """Load Real-ESRGAN with anime_6B model — best for line art."""
        model = RRDBNet(
            num_in_ch=3, num_out_ch=3,
            num_feat=64, num_block=6,         # anime_6B = 6 blocks
            num_grow_ch=32, scale=4
        )
        upsampler = RealESRGANer(
            scale=4,
            model_path='weights/RealESRGAN_x4plus_anime_6B.pth',
            model=model,
            tile=0,                           # No tiling needed for tiny crops
            tile_pad=10,
            pre_pad=0,
            half=False                        # float32 for small crops
        )
        return upsampler

    def preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        """
        Critical preprocessing pipeline before upscaling.
        Cleans noise and sharpens line structure.
        """
        # 1. Convert to grayscale
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

        # 2. CLAHE — enhance local contrast for faint symbols
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(2, 2))
        enhanced = clahe.apply(gray)

        # 3. Adaptive thresholding — binarize, remove noise
        binary = cv2.adaptiveThreshold(
            enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=5,                      # Small block for tiny images
            C=3
        )

        # 4. Morphological closing — reconnect broken symbol lines
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 5. Convert back to BGR for ESRGAN input
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    def pad_to_square(self, img: np.ndarray) -> np.ndarray:
        """Pad image to square with white background, preserving aspect ratio."""
        h, w = img.shape[:2]
        max_dim = max(h, w)
        pad_h = max_dim - h
        pad_w = max_dim - w

        # White padding (255) — blueprints have white backgrounds
        padded = cv2.copyMakeBorder(
            img,
            top=pad_h // 2, bottom=pad_h - pad_h // 2,
            left=pad_w // 2, right=pad_w - pad_w // 2,
            borderType=cv2.BORDER_CONSTANT,
            value=[255, 255, 255]
        )
        return padded

    def upscale(self, crop_bgr: np.ndarray) -> np.ndarray:
        """
        Main upscaling entry point with adaptive method selection.

        Decision logic:
        - Crop min_dim < tiny_threshold (32px): Real-ESRGAN anime (AI upscale)
        - Crop min_dim >= tiny_threshold: Lanczos interpolation
        """
        h, w = crop_bgr.shape[:2]
        min_dim = min(h, w)

        # Preprocess first — always
        preprocessed = self.preprocess_crop(crop_bgr)

        # Pad to square — always
        squared = self.pad_to_square(preprocessed)

        if min_dim < self.tiny_threshold:
            # === AI Upscaling Path (Real-ESRGAN anime_6B) ===
            # This path handles 11×16, 14×11, 18×26 crops
            upscaled_bgr, _ = self.esrgan_model.enhance(squared, outscale=4)
        else:
            # === Lanczos Path (sufficient for larger crops) ===
            sq_size = squared.shape[0]
            scale = self.target_size / sq_size
            upscaled_bgr = cv2.resize(
                squared,
                (int(sq_size * scale), int(sq_size * scale)),
                interpolation=cv2.INTER_LANCZOS4
            )

        # Final resize to target_size × target_size (224×224)
        final = cv2.resize(
            upscaled_bgr,
            (self.target_size, self.target_size),
            interpolation=cv2.INTER_LANCZOS4
        )
        return final


class CropExtractor:
    """
    Extracts and upscales detected regions from blueprint image.
    """

    def __init__(self, config: dict):
        self.upscaler = IntelligentUpscaler(config)
        self.output_dir = Path(config['paths']['upscaled_crops'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_all(
        self,
        blueprint_img: np.ndarray,
        detections: list[dict],
        blueprint_name: str
    ) -> list[dict]:
        """
        Extract all detected bounding boxes, upscale, and save.

        Args:
            blueprint_img: Full-resolution blueprint (BGR numpy array)
            detections: List of YOLO detection dicts with keys:
                        [bbox, confidence, class_hint, detection_id]
            blueprint_name: Source blueprint filename (for namespacing)

        Returns:
            List of crop metadata dicts for downstream stages
        """
        crops_metadata = []
        img_h, img_w = blueprint_img.shape[:2]

        for det in detections:
            det_id = det['detection_id']
            x1, y1, x2, y2 = det['bbox']

            # Safety clamp to image bounds
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(img_w, int(x2))
            y2 = min(img_h, int(y2))

            # Skip degenerate boxes
            if (x2 - x1) < 3 or (y2 - y1) < 3:
                continue

            # Crop from blueprint
            crop = blueprint_img[y1:y2, x1:x2]
            original_size = (x2 - x1, y2 - y1)

            # Upscale
            upscaled = self.upscaler.upscale(crop)

            # Save
            crop_filename = f"{blueprint_name}_det{det_id:05d}.png"
            crop_path = self.output_dir / crop_filename
            cv2.imwrite(str(crop_path), upscaled)

            crops_metadata.append({
                'detection_id': det_id,
                'crop_path': str(crop_path),
                'bbox': [x1, y1, x2, y2],
                'original_size': original_size,
                'yolo_confidence': det['confidence'],
                'yolo_class_hint': det.get('class_hint', 'unknown')
            })

        return crops_metadata
