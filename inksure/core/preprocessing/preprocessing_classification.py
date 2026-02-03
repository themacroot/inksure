"""
Preprocessing Pipeline for Classification Models (DaGAM, ResNet, etc.)

This module provides preprocessing that EXACTLY matches the training pipeline
used in train_dagam_paper.py. This ensures consistency between training and serving.

Key preprocessing steps for classification:
1. Convert to grayscale
2. Crop to content using Otsu threshold
3. INVERT image (strokes white on black background)
4. Apply CLAHE for contrast enhancement
5. Resize maintaining aspect ratio, center on black canvas
6. Normalize to [-1, 1] range

Usage:
    from inksure.core.preprocessing_classification import ClassificationPreprocessor

    preprocessor = ClassificationPreprocessor()  # DaGAM defaults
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


class ClassificationPreprocessor:
    """
    Preprocessor for classification models (DaGAM-Trans, ResNet, etc.)

    This preprocessing EXACTLY matches train_dagam_paper.py to ensure
    consistent behavior between training and serving.

    Key features:
    - Inverted images (strokes white on black background)
    - CLAHE contrast enhancement
    - [-1, 1] normalization for proper gradient flow
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        invert: bool = True,  # Strokes white on black
        use_clahe: bool = True,  # CLAHE contrast enhancement
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: Tuple[int, int] = (8, 8),
        crop_padding: int = 15,  # Match training padding
        resize_scale_factor: float = 0.85,  # Match training scale
        normalize_range: str = 'minusone_one',  # [-1, 1] for transformers
    ):
        """
        Initialize classifier preprocessor.

        Args:
            target_size: Output size (height, width)
            invert: Invert image so strokes are white on black
            use_clahe: Apply CLAHE contrast enhancement
            clahe_clip_limit: CLAHE clip limit
            clahe_tile_size: CLAHE tile grid size
            crop_padding: Padding when cropping to signature content
            resize_scale_factor: Scale factor for resize (0.85 = 15% margin)
            normalize_range: 'minusone_one' for [-1, 1] or 'zero_one' for [0, 1]
        """
        self.target_size = target_size
        self.invert = invert
        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        self.crop_padding = crop_padding
        self.resize_scale_factor = resize_scale_factor
        self.normalize_range = normalize_range

        # Create CLAHE object
        if self.use_clahe:
            self._clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_tile_size
            )

    def decode_image(self, image_data: Union[str, bytes]) -> np.ndarray:
        """
        Decode image from various formats.

        Args:
            image_data: Base64 encoded string, bytes, or file path

        Returns:
            numpy array of image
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

            # Decode bytes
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

    def crop_to_content(self, image: np.ndarray) -> np.ndarray:
        """
        Crop image to signature content using Otsu threshold.

        This exactly matches train_dagam_paper.py:
        - Uses THRESH_BINARY_INV + THRESH_OTSU to find signature pixels
        - Adds configurable padding around bounding box
        """
        # Find signature pixels using Otsu threshold
        _, binary = cv2.threshold(
            image, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        coords = cv2.findNonZero(binary)

        if coords is not None and len(coords) > 0:
            x, y, w, h = cv2.boundingRect(coords)

            # Add padding
            pad = self.crop_padding
            x = max(0, x - pad)
            y = max(0, y - pad)
            w = min(image.shape[1] - x, w + 2 * pad)
            h = min(image.shape[0] - y, h + 2 * pad)

            return image[y:y+h, x:x+w]

        return image

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement."""
        if not self.use_clahe:
            return image
        return self._clahe.apply(image)

    def resize_maintain_aspect(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size maintaining aspect ratio.

        This exactly matches train_dagam_paper.py:
        - Calculates scale to fit within target with margin (scale * 0.85)
        - Uses INTER_AREA for downscaling, INTER_LINEAR for upscaling
        - Centers on BLACK canvas (for inverted images)
        """
        th, tw = self.target_size
        oh, ow = image.shape[:2]

        # Calculate scale factor with margin
        scale = min(tw / ow, th / oh) * self.resize_scale_factor

        # Ensure minimum dimensions
        nw = max(1, int(ow * scale))
        nh = max(1, int(oh * scale))

        # Choose interpolation based on scaling direction
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (nw, nh), interpolation=interpolation)

        # Create canvas - BLACK for inverted images (DaGAM default)
        if self.invert:
            canvas = np.zeros((th, tw), dtype=np.uint8)
        else:
            canvas = np.ones((th, tw), dtype=np.uint8) * 255

        # Center the signature
        y_offset = (th - nh) // 2
        x_offset = (tw - nw) // 2
        canvas[y_offset:y_offset+nh, x_offset:x_offset+nw] = resized

        return canvas

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize pixel values.

        For classification (DaGAM): [-1, 1] range
            (image / 255.0 - 0.5) / 0.5 = (image - 127.5) / 127.5

        For other models: [0, 1] range
            image / 255.0
        """
        image_float = image.astype(np.float32) / 255.0

        if self.normalize_range == 'minusone_one':
            # [-1, 1] normalization for transformers
            return (image_float - 0.5) / 0.5
        else:
            # [0, 1] normalization
            return image_float

    def preprocess(self, image_data: Union[str, bytes, np.ndarray]) -> np.ndarray:
        """
        Complete preprocessing pipeline for classification.

        This exactly matches train_dagam_paper.py preprocessing:
        1. Convert to grayscale
        2. Crop to content with Otsu threshold
        3. Invert (strokes white on black)
        4. Apply CLAHE
        5. Resize maintaining aspect ratio
        6. Normalize to [-1, 1]

        Args:
            image_data: Image as file path, base64 string, bytes, or numpy array

        Returns:
            Preprocessed image as float32 array
            Shape: (height, width)
            Range: [-1, 1] (default) or [0, 1]
        """
        # Decode if necessary
        if isinstance(image_data, (str, bytes)):
            image = self.decode_image(image_data)
        else:
            image = image_data.copy()

        # Convert to grayscale
        image = self.to_grayscale(image)

        # Crop to signature content (using Otsu threshold)
        image = self.crop_to_content(image)

        # CRITICAL: Invert so strokes are white (high values) on black background
        # This is standard for signature recognition - strokes should be the signal
        if self.invert:
            image = 255 - image

        # Apply CLAHE for contrast enhancement (helps with faint strokes)
        image = self.apply_clahe(image)

        # Resize maintaining aspect ratio, center on canvas
        image = self.resize_maintain_aspect(image)

        # Normalize to target range
        image = self.normalize(image)

        return image.astype(np.float32)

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
            images: List of image data (paths, bytes, or arrays)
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

    def validate_image(
        self,
        image_data: str,
        max_size_mb: int = 5,
        allowed_formats: Tuple[str, ...] = ('jpeg', 'jpg', 'png')
    ) -> bool:
        """
        Validate image format and size.

        Args:
            image_data: Base64 encoded image string
            max_size_mb: Maximum allowed size in MB
            allowed_formats: Tuple of allowed image formats

        Returns:
            True if valid

        Raises:
            ValueError: If validation fails
        """
        try:
            # Decode base64
            if ',' in image_data:
                image_data = image_data.split(',')[1]

            img_bytes = base64.b64decode(image_data)

            # Check size
            size_mb = len(img_bytes) / (1024 * 1024)
            if size_mb > max_size_mb:
                raise ValueError(f"Image size {size_mb:.2f}MB exceeds limit of {max_size_mb}MB")

            # Check format
            img = Image.open(io.BytesIO(img_bytes))
            if img.format and img.format.lower() not in allowed_formats:
                raise ValueError(f"Unsupported format: {img.format}. Allowed: {allowed_formats}")

            return True

        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Image validation failed: {str(e)}")


class DaGAMPreprocessor(ClassificationPreprocessor):
    """
    Preprocessor specifically configured for DaGAM-Trans model.

    Uses optimal settings that match train_dagam_paper.py exactly:
    - Target size: 224x224 (standard transformer input)
    - Invert: True (strokes white on black)
    - CLAHE: Enabled with clipLimit=2.0, tileGridSize=(8, 8)
    - Normalize: [-1, 1] range
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        **kwargs
    ):
        # Set DaGAM-specific defaults
        defaults = {
            'invert': True,
            'use_clahe': True,
            'clahe_clip_limit': 2.0,
            'clahe_tile_size': (8, 8),
            'crop_padding': 15,
            'resize_scale_factor': 0.85,
            'normalize_range': 'minusone_one',
        }
        defaults.update(kwargs)

        super().__init__(target_size=target_size, **defaults)


class ResNetPreprocessor(ClassificationPreprocessor):
    """
    Preprocessor for ResNet-based classifiers (SimpleClassifier).

    Uses standard settings:
    - Target size: 224x224
    - No inversion (strokes dark on white)
    - No CLAHE
    - Normalize: [0, 1] range
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        **kwargs
    ):
        # Set ResNet-specific defaults
        defaults = {
            'invert': False,  # Keep standard orientation
            'use_clahe': False,
            'crop_padding': 10,
            'resize_scale_factor': 0.85,
            'normalize_range': 'zero_one',  # Standard [0, 1]
        }
        defaults.update(kwargs)

        super().__init__(target_size=target_size, **defaults)
