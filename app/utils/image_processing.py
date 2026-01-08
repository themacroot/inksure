import cv2
import numpy as np
from PIL import Image
import io
import base64
from typing import Tuple, Optional
from loguru import logger


class SignaturePreprocessor:
    """Preprocesses signature images for model input"""

    def __init__(self, target_size: Tuple[int, int] = (150, 220)):
        self.target_size = target_size

    def preprocess(self, image_data: str) -> np.ndarray:
        """
        Main preprocessing pipeline
        Args:
            image_data: Base64 encoded image string
        Returns:
            Preprocessed numpy array
        """
        try:
            # Decode base64
            img = self._decode_base64(image_data)

            # Convert to grayscale
            gray = self._to_grayscale(img)

            # Remove background noise
            denoised = self._remove_background(gray)

            # Crop to signature bounds
            cropped = self._crop_to_signature(denoised)

            # Enhance contrast
            enhanced = self._enhance_contrast(cropped)

            # Binarize
            binary = self._binarize(enhanced)

            # Resize to target
            resized = self._resize(binary, self.target_size)

            # Normalize
            normalized = self._normalize(resized)

            return normalized

        except Exception as e:
            logger.error(f"Preprocessing failed: {str(e)}")
            raise ValueError(f"Image preprocessing error: {str(e)}")

    def _decode_base64(self, image_data: str) -> np.ndarray:
        """Decode base64 image to numpy array"""
        # Remove data URL prefix if present
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        img_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(img_bytes))
        return np.array(img)

    def _to_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert to grayscale if needed"""
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img

    def _remove_background(self, img: np.ndarray) -> np.ndarray:
        """Remove background noise using adaptive thresholding"""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(img, (5, 5), 0)

        # Adaptive thresholding to separate signature from background
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        # Morphological operations to clean up
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

        return cleaned

    def _crop_to_signature(self, img: np.ndarray) -> np.ndarray:
        """Crop image to signature bounding box"""
        # Find contours
        contours, _ = cv2.findContours(
            img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return img

        # Get bounding box of all contours
        x_min, y_min = img.shape[1], img.shape[0]
        x_max, y_max = 0, 0

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            x_min = min(x_min, x)
            y_min = min(y_min, y)
            x_max = max(x_max, x + w)
            y_max = max(y_max, y + h)

        # Add padding
        padding = 10
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(img.shape[1], x_max + padding)
        y_max = min(img.shape[0], y_max + padding)

        return img[y_min:y_max, x_min:x_max]

    def _enhance_contrast(self, img: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)

    def _binarize(self, img: np.ndarray) -> np.ndarray:
        """Apply Otsu's thresholding"""
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def _resize(self, img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize while maintaining aspect ratio"""
        h, w = img.shape
        target_w, target_h = target_size

        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Resize
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Create canvas and center image
        canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        return canvas

    def _normalize(self, img: np.ndarray) -> np.ndarray:
        """Normalize pixel values to [0, 1]"""
        return img.astype(np.float32) / 255.0

    def validate_image(self, image_data: str, max_size_mb: int = 5) -> bool:
        """Validate image format and size"""
        try:
            # Check size
            img_bytes = base64.b64decode(image_data.split(',')[1] if ',' in image_data else image_data)
            size_mb = len(img_bytes) / (1024 * 1024)

            if size_mb > max_size_mb:
                raise ValueError(f"Image size {size_mb:.2f}MB exceeds limit of {max_size_mb}MB")

            # Check format
            img = Image.open(io.BytesIO(img_bytes))
            if img.format.lower() not in ['jpeg', 'jpg', 'png']:
                raise ValueError(f"Unsupported format: {img.format}")

            return True

        except Exception as e:
            logger.error(f"Image validation failed: {str(e)}")
            raise

