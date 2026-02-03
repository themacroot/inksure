"""
Preprocessing Pipeline for Verification Models (Siamese Networks)

This module provides preprocessing optimized for Siamese network-based
signature verification. Unlike classification, verification compares
two signatures to determine if they're from the same person.

Key principles for Siamese verification:
1. Preserve stroke intensity variations (NO binarization!)
2. Keep signature dark on white background (standard orientation)
3. Minimal processing to preserve discriminative features
4. Consistent preprocessing for reference and query signatures

Usage:
    from inksure.core.preprocessing_verification import VerificationPreprocessor

    preprocessor = VerificationPreprocessor()
    tensor = preprocessor.preprocess_to_tensor(image_path, device)
"""
import numpy as np
from PIL import Image
import io
import base64
from typing import Tuple, Optional, Union
import torch
import cv2
from loguru import logger


class VerificationPreprocessor:
    """
    Preprocessor for Siamese verification networks.

    Optimized for comparing signatures:
    - Preserves stroke intensity (critical for discrimination)
    - Uses grayscale without binarization
    - Normalizes to [0, 1] range
    - Optional denoising and background normalization

    WARNING: Do NOT use binarization for Siamese models!
    Binarization destroys discriminative features and causes
    genuine-forged similarity to become ~0.999 (broken).
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (155, 220),  # SigNet paper standard (height, width)
        resize: bool = True,  # Set False for FCN models
        denoise: bool = True,
        remove_borders: bool = True,
        normalize_background: bool = False,  # Can cause issues if not trained with it
        deskew: bool = False,
        contrast_enhance: bool = False,  # Generally hurts Siamese performance
        crop_padding: int = 10,
        resize_scale_factor: float = 0.85,
    ):
        """
        Initialize verification preprocessor.

        Args:
            target_size: Output size (height, width) - SigNet uses (155, 220)
            resize: Whether to resize (False for FCN models)
            denoise: Apply bilateral filter denoising
            remove_borders: Crop to signature content
            normalize_background: Normalize background to white
            deskew: Correct rotation/skew
            contrast_enhance: Apply CLAHE (usually hurts Siamese)
            crop_padding: Padding when cropping
            resize_scale_factor: Scale factor for resize
        """
        self.target_size = target_size
        self.resize = resize
        self.denoise = denoise
        self.remove_borders = remove_borders
        self.normalize_background = normalize_background
        self.deskew = deskew
        self.contrast_enhance = contrast_enhance
        self.crop_padding = crop_padding
        self.resize_scale_factor = resize_scale_factor

        # CLAHE for optional contrast enhancement
        if self.contrast_enhance:
            self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def decode_image(self, image_data: Union[str, bytes]) -> np.ndarray:
        """
        Decode image from various formats.

        Args:
            image_data: Base64 encoded string, bytes, or file path

        Returns:
            numpy array of image (grayscale)
        """
        try:
            if isinstance(image_data, str):
                # Check if it's a file path
                if not image_data.startswith('data:') and ('/' in image_data or '\\' in image_data):
                    image = cv2.imread(image_data, cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        raise ValueError(f"Could not load image: {image_data}")
                    return image

                # Remove data URL prefix if present
                if ',' in image_data:
                    image_data = image_data.split(',')[1]

                img_bytes = base64.b64decode(image_data)
            else:
                img_bytes = image_data

            nparr = np.frombuffer(img_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

            if image is None:
                raise ValueError("Failed to decode image bytes")

            return image

        except Exception as e:
            raise ValueError(f"Error decoding image: {str(e)}")

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale if needed."""
        if len(image.shape) == 2:
            return image

        if image.shape[2] == 4:  # RGBA
            return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.shape[2] == 3:  # RGB/BGR
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        return image

    def deskew_image(self, image: np.ndarray) -> np.ndarray:
        """
        Correct rotation/skew in signature.

        Uses minimum area rectangle to find rotation angle.
        """
        # Find signature pixels (dark pixels)
        coords = np.column_stack(np.where(image < 128))

        if len(coords) == 0:
            return image

        try:
            angle = cv2.minAreaRect(coords)[-1]

            # Adjust angle based on quadrant
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle

            # Only correct if angle is significant but not extreme
            if abs(angle) < 0.3 or abs(angle) > 15:
                return image

            # Rotate the image
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)

            # Calculate new bounding box
            cos_val = np.abs(M[0, 0])
            sin_val = np.abs(M[0, 1])
            new_w = int((h * sin_val) + (w * cos_val))
            new_h = int((h * cos_val) + (w * sin_val))

            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]

            rotated = cv2.warpAffine(
                image, M, (new_w, new_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255  # White background
            )

            return rotated

        except Exception as e:
            logger.warning(f"Deskew failed: {e}")
            return image

    def remove_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise while preserving signature edge details.

        Uses bilateral filter which preserves edges better than Gaussian.
        """
        denoised = cv2.bilateralFilter(image, 5, 50, 50)

        # Gentle morphological opening to remove small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)

        return denoised

    def normalize_bg(self, image: np.ndarray, target_bg_value: int = 255) -> np.ndarray:
        """
        Normalize background to pure white, preserving signature strokes.

        Removes background artifacts like scanner grain that could bias the model.
        """
        # Identify signature pixels using Otsu
        _, signature_mask = cv2.threshold(
            image, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Dilate mask to protect stroke edges
        dilate_kernel = np.ones((3, 3), np.uint8)
        signature_mask = cv2.dilate(signature_mask, dilate_kernel, iterations=1)

        # Estimate background using morphological opening
        min_dim = min(image.shape[:2])
        kernel_size = max(15, min(31, min_dim // 10))
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        background = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        background = cv2.GaussianBlur(background, (15, 15), 0)

        # Ensure reasonable background estimate
        bg_min_threshold = 180
        background = np.maximum(background, bg_min_threshold)

        # Calculate correction factor
        background_float = background.astype(np.float32)
        correction = target_bg_value / background_float
        correction = np.clip(correction, 0.8, 1.5)

        # Apply correction only to background
        corrected = image.astype(np.float32) * correction
        corrected = np.clip(corrected, 0, 255).astype(np.uint8)

        # Restore original signature pixels
        corrected = np.where(signature_mask > 0, image, corrected)

        return corrected

    def crop_to_signature(self, image: np.ndarray) -> np.ndarray:
        """
        Crop to signature content, removing excess borders.
        """
        # White background - invert to find dark signature
        if np.mean(image) > 127:
            mask = 255 - image
        else:
            mask = image

        _, mask = cv2.threshold(mask, 30, 255, cv2.THRESH_BINARY)

        coords = cv2.findNonZero(mask)

        if coords is None or len(coords) == 0:
            return image

        x, y, w, h = cv2.boundingRect(coords)

        # Add padding
        pad = self.crop_padding
        x = max(0, x - pad)
        y = max(0, y - pad)
        h_end = min(image.shape[0], y + h + 2 * pad)
        w_end = min(image.shape[1], x + w + 2 * pad)

        return image[y:h_end, x:w_end]

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size maintaining aspect ratio.
        Centers on WHITE canvas (strokes are dark).
        """
        h, w = image.shape[:2]
        target_h, target_w = self.target_size

        # Calculate scaling factor
        scale = min(target_w / w, target_h / h) * self.resize_scale_factor

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        # Choose interpolation
        if scale < 1:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # White canvas for standard orientation (dark strokes)
        canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255

        # Center the signature
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        return canvas

    def preprocess(self, image_data: Union[str, bytes, np.ndarray]) -> np.ndarray:
        """
        Complete preprocessing pipeline for Siamese verification.

        Pipeline:
        1. Convert to grayscale
        2. Deskew (optional)
        3. Denoise (optional)
        4. Normalize background (optional)
        5. Contrast enhance (optional, usually disabled)
        6. Crop to content
        7. Resize to target size
        8. Normalize to [0, 1]

        Args:
            image_data: Image as file path, base64 string, bytes, or numpy array

        Returns:
            Preprocessed image as float32 array
            Shape: (height, width)
            Range: [0, 1]
        """
        # Decode if necessary
        if isinstance(image_data, (str, bytes)):
            image = self.decode_image(image_data)
        else:
            image = image_data.copy()

        # Convert to grayscale
        image = self.to_grayscale(image)

        # Deskew
        if self.deskew:
            image = self.deskew_image(image)

        # Denoise
        if self.denoise:
            image = self.remove_noise(image)

        # Normalize background
        if self.normalize_background:
            image = self.normalize_bg(image)

        # Contrast enhancement (usually disabled for Siamese)
        if self.contrast_enhance:
            image = self._clahe.apply(image)

        # Crop to signature content
        if self.remove_borders:
            image = self.crop_to_signature(image)

        # Resize to target size
        if self.resize:
            image = self.resize_image(image)

        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0

        return image

    def preprocess_to_tensor(
        self,
        image_data: Union[str, bytes, np.ndarray],
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Preprocess image and convert to PyTorch tensor.

        Args:
            image_data: Image data in any supported format
            device: Target device for tensor

        Returns:
            Tensor of shape (1, 1, height, width)
        """
        processed = self.preprocess(image_data)
        tensor = torch.from_numpy(processed).unsqueeze(0).unsqueeze(0)

        if device is not None:
            tensor = tensor.to(device)

        return tensor

    def preprocess_batch(
        self,
        images: list,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Preprocess a batch of images.

        Args:
            images: List of image data
            device: Target device

        Returns:
            Tensor of shape (B, 1, H, W)
        """
        processed = [self.preprocess(img) for img in images]
        batch = np.stack(processed, axis=0)
        tensor = torch.from_numpy(batch).unsqueeze(1)

        if device is not None:
            tensor = tensor.to(device)

        return tensor


class SigNetPreprocessor(VerificationPreprocessor):
    """
    Preprocessor specifically configured for SigNet-style models.

    Uses settings from SigNet paper (Dey et al., 2017):
    - Target size: 155x220 (height x width)
    - Grayscale, normalized to [0, 1]
    - Denoising enabled
    - NO binarization, NO contrast enhancement
    - Background normalization enabled (matches training pipeline)
    """

    def __init__(self, **kwargs):
        defaults = {
            'target_size': (155, 220),  # SigNet standard
            'resize': True,
            'denoise': True,
            'remove_borders': True,
            'normalize_background': True,  # Matches training pipeline
            'deskew': False,
            'contrast_enhance': False,
            'crop_padding': 10,
            'resize_scale_factor': 0.85,
        }
        defaults.update(kwargs)
        super().__init__(**defaults)


class ConvNeXtPreprocessor(VerificationPreprocessor):
    """
    Preprocessor for ConvNeXt-based verification.

    Can work with larger images (no resize for FCN mode).
    Background normalization enabled to match training pipeline.
    """

    def __init__(self, resize: bool = False, **kwargs):
        defaults = {
            'target_size': (155, 220),
            'resize': resize,  # False for FCN mode
            'denoise': True,
            'remove_borders': True,
            'normalize_background': True,  # Matches training pipeline
            'deskew': False,
            'contrast_enhance': False,
            'crop_padding': 10,
            'resize_scale_factor': 0.85,
        }
        defaults.update(kwargs)
        super().__init__(**defaults)


class SigNetCNNPreprocessor(VerificationPreprocessor):
    """
    Preprocessor for SigNet CNN (fixed-size input) verification.

    Uses fixed-size input like standard CNNs:
    - Target size: 155x220 (SigNet paper standard)
    - Resize enabled for fixed input
    - Grayscale, normalized to [0, 1]
    - Background normalization enabled (matches training pipeline)
    """

    def __init__(self, **kwargs):
        defaults = {
            'target_size': (155, 220),  # SigNet standard
            'resize': True,  # CNN requires fixed size
            'denoise': True,
            'remove_borders': True,
            'normalize_background': True,  # Matches training pipeline
            'deskew': False,
            'contrast_enhance': False,
            'crop_padding': 10,
            'resize_scale_factor': 0.85,
        }
        defaults.update(kwargs)
        super().__init__(**defaults)


class SigNetFCNPreprocessor(VerificationPreprocessor):
    """
    Preprocessor for SigNet FCN (Fully Convolutional Network) verification.

    FCN models can handle variable-size inputs:
    - No resize (preserves original aspect ratio)
    - Grayscale, normalized to [0, 1]
    - Better for signatures with varying aspect ratios
    - Background normalization enabled (matches training pipeline)
    """

    def __init__(self, **kwargs):
        defaults = {
            'target_size': (155, 220),  # Only used if resize=True
            'resize': False,  # FCN handles variable sizes
            'denoise': True,
            'remove_borders': True,
            'normalize_background': True,  # Matches training pipeline
            'deskew': False,
            'contrast_enhance': False,
            'crop_padding': 10,
            'resize_scale_factor': 0.85,
        }
        defaults.update(kwargs)
        super().__init__(**defaults)

