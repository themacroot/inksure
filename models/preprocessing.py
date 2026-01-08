"""
Image preprocessing pipeline for signature verification
Handles mobile uploads and prepares them for model inference
"""
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import io
import base64
from typing import Tuple, Optional
import torch
import cv2


class SignaturePreprocessor:
    """
    Comprehensive preprocessing pipeline for signature images
    """
    def __init__(
        self,
        target_size: Tuple[int, int] = (155, 220),  # SigNet paper standard
        grayscale: bool = True,
        normalize: bool = True,
        denoise: bool = True,
        binarize: bool = True,
        contrast_enhance: bool = True
    ):
        """
        Args:
            target_size: (height, width) for resizing
            grayscale: Convert to grayscale
            normalize: Normalize pixel values
            denoise: Apply denoising
            binarize: Apply binarization
            contrast_enhance: Enhance contrast
        """
        self.target_size = target_size
        self.grayscale = grayscale
        self.normalize = normalize
        self.denoise = denoise
        self.binarize = binarize
        self.contrast_enhance = contrast_enhance

    def decode_image(self, image_data: str) -> np.ndarray:
        """
        Decode base64 encoded image or load from bytes

        Args:
            image_data: Base64 encoded image string or bytes

        Returns:
            numpy array of image
        """
        try:
            # Try base64 decode
            if isinstance(image_data, str):
                # Remove data URL prefix if present
                if ',' in image_data:
                    image_data = image_data.split(',')[1]
                img_bytes = base64.b64decode(image_data)
            else:
                img_bytes = image_data

            # Convert to PIL Image
            image = Image.open(io.BytesIO(img_bytes))

            # Convert to numpy array
            img_array = np.array(image)

            return img_array
        except Exception as e:
            raise ValueError(f"Error decoding image: {str(e)}")

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale"""
        if len(image.shape) == 3:
            if image.shape[2] == 4:  # RGBA
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
            elif image.shape[2] == 3:  # RGB
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    def remove_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise using multiple techniques
        """
        # Gaussian blur to reduce noise
        denoised = cv2.GaussianBlur(image, (3, 3), 0)

        # Morphological operations to clean up
        kernel = np.ones((2, 2), np.uint8)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)

        return denoised

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        return enhanced

    def binarize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply adaptive thresholding for binarization
        """
        # Use Otsu's method for automatic threshold
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invert if background is dark (signature should be dark on white)
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        return binary

    def remove_borders(self, image: np.ndarray, padding: int = 10) -> np.ndarray:
        """
        Crop to signature content only, removing excess borders
        """
        # Find signature content
        coords = cv2.findNonZero(cv2.bitwise_not(image))

        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)

            # Add padding
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)

            # Crop
            cropped = image[y:y+h, x:x+w]
            return cropped

        return image

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size while maintaining aspect ratio using PIL
        """
        h, w = image.shape[:2]
        target_h, target_w = self.target_size

        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)

        # Calculate new size
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Convert to PIL Image for resizing
        pil_img = Image.fromarray(image)
        resized = pil_img.resize((new_w, new_h), Image.LANCZOS)
        resized = np.array(resized)

        # Create canvas with target size
        canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255

        # Center the signature on canvas
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        return canvas

    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize pixel values to [0, 1] range
        """
        normalized = image.astype(np.float32) / 255.0
        return normalized

    def preprocess(self, image_data: str) -> np.ndarray:
        """
        Complete preprocessing pipeline

        Args:
            image_data: Base64 encoded image string

        Returns:
            Preprocessed numpy array ready for model
        """
        # Decode image
        image = self.decode_image(image_data)

        # Convert to grayscale
        if self.grayscale:
            image = self.to_grayscale(image)

        # Denoise
        if self.denoise:
            image = self.remove_noise(image)

        # Enhance contrast
        if self.contrast_enhance:
            image = self.enhance_contrast(image)

        # Binarize
        if self.binarize:
            image = self.binarize_image(image)

        # Remove borders and crop to content
        image = self.remove_borders(image)

        # Resize to target size
        image = self.resize_image(image)

        # Normalize
        if self.normalize:
            image = self.normalize_image(image)

        return image

    def to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """
        Convert numpy array to PyTorch tensor

        Args:
            image: Preprocessed numpy array

        Returns:
            PyTorch tensor with shape (1, 1, H, W)
        """
        # Add channel dimension if needed
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)

        # Convert to tensor
        tensor = torch.from_numpy(image).float()

        # Add batch dimension
        tensor = tensor.unsqueeze(0)

        return tensor

    def preprocess_to_tensor(self, image_data: str) -> torch.Tensor:
        """
        Complete pipeline from base64 to tensor

        Args:
            image_data: Base64 encoded image string

        Returns:
            PyTorch tensor ready for model inference
        """
        image = self.preprocess(image_data)
        tensor = self.to_tensor(image)
        return tensor

