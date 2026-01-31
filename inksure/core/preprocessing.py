"""
Image Preprocessing Pipeline for Signature Verification
Handles various input formats and prepares images for model inference

Preprocessing follows signature verification literature:
- SigNet (Dey et al., 2017): 155x220 grayscale, normalized
- DaGAM-Trans (2025): Additional thin-plate spline normalization,
  stroke width normalization, and morphological preprocessing
"""
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import io
import base64
from typing import Tuple, Optional, Union
import torch
import cv2
from loguru import logger
from scipy import ndimage
from scipy.interpolate import RBFInterpolator


class SignaturePreprocessor:
    """
    Comprehensive preprocessing pipeline for signature images
    Supports base64 encoded images, file paths, PIL Images, and numpy arrays

    For FCN (Fully Convolutional) model: set resize=False to preserve original size
    For Fixed-size model: set resize=True (default)

    Model-specific preprocessing:
    - For Siamese/CNN models: grayscale with stroke intensity preserved
    - For Graph Attention models: binary with skeletonization for graph construction
    - For DaGAM-Trans: INVERTED images (strokes white on black) with CLAHE enhancement

    IMPORTANT: Binarization destroys discriminative features for Siamese models!
    - With binarize=True: genuine-forged similarity = 0.999 (BROKEN for Siamese)
    - With binarize=False: genuine-forged similarity = 0.29 (CORRECT for Siamese)
    - For Graph models: binarize=True is REQUIRED for graph construction
    - For DaGAM: Use model_type='dagam' for optimal preprocessing
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (155, 220),  # SigNet paper standard (height, width)
        resize: bool = True,  # Set False for FCN model
        grayscale: bool = True,
        normalize: bool = True,
        denoise: bool = True,
        binarize: bool = False,  # DISABLED by default - destroys discriminative features for Siamese!
        contrast_enhance: bool = False,  # DISABLED by default - destroys stroke intensity
        remove_borders: bool = True,
        normalize_background: bool = False,  # DISABLED - causes 1.0 similarity! Retrain model first.
        deskew: bool = False,  # Correct rotation/skew - critical for graph models
        skeletonize: bool = False,  # Extract skeleton - essential for graph models
        normalize_stroke_width: bool = False,  # Normalize stroke width for consistency
        model_type: str = 'siamese'  # 'siamese' or 'graph' - sets optimal defaults
    ):
        """
        Initialize preprocessor

        Args:
            target_size: (height, width) for resizing - only used if resize=True
            resize: Whether to resize to target_size (False for FCN model)
            grayscale: Convert to grayscale
            normalize: Normalize pixel values to [0, 1]
            denoise: Apply denoising
            binarize: Apply binarization (CAUTION: destroys discriminative features for Siamese!)
            contrast_enhance: Enhance contrast using CLAHE (CAUTION: use with care)
            remove_borders: Crop to signature content
            normalize_background: Normalize background to pure white (removes scanner grain bias)
            deskew: Correct rotation/skew in signature (critical for graph models)
            skeletonize: Extract signature skeleton (essential for graph models)
            normalize_stroke_width: Normalize stroke width for consistency
            model_type: 'siamese' or 'graph' - automatically sets optimal preprocessing
        """
        self.model_type = model_type

        # Set generic defaults first
        self.target_size = target_size
        self.resize = resize
        self.grayscale = grayscale
        self.normalize = normalize
        self.denoise = denoise
        self.remove_borders = remove_borders
        self.normalize_background = normalize_background

        # Apply model-specific overrides if model_type is specified
        if model_type == 'dagam':
            # DaGAM-Trans: CRITICAL preprocessing for proper learning
            # - Invert: strokes become white on black (signal on zero background)
            # - CLAHE: enhance contrast for better feature discrimination
            # - Normalize to [-1, 1] for proper gradient flow
            self.resize = True
            self.target_size = (224, 224)  # Standard transformer input size
            self.binarize = False  # Don't binarize - preserves stroke intensity
            self.deskew = False
            self.skeletonize = False
            self.contrast_enhance = True  # Use CLAHE
            self.normalize_stroke_width = False
            self.invert_image = True  # NEW: Invert so strokes are white
            self.use_dagam_normalization = True  # NEW: Normalize to [-1, 1]
            self.denoise = False  # Keep preprocessing simple like train_dagam_paper.py
            self.normalize_background = False
        elif model_type == 'graph':
            self.resize = True  # CRITICAL: Must resize for batching (variable sizes break training!)
            self.target_size = (224, 224)  # Standard transformer input size
            # Graph models need binary, skeletonized input
            self.binarize = False
            self.deskew = True
            self.skeletonize = True
            self.contrast_enhance = False  # Helps separation
            self.normalize_stroke_width = False
            self.invert_image = False
            self.use_dagam_normalization = False
        elif model_type == 'siamese':
            # Siamese models need grayscale with stroke intensity
            self.resize = resize
            self.binarize = binarize
            self.deskew = deskew
            self.skeletonize = skeletonize
            self.contrast_enhance = contrast_enhance
            self.normalize_stroke_width = normalize_stroke_width
            self.invert_image = False
            self.use_dagam_normalization = False
        else:
            # Custom settings
            self.binarize = binarize
            self.deskew = deskew
            self.skeletonize = skeletonize
            self.contrast_enhance = contrast_enhance
            self.normalize_stroke_width = normalize_stroke_width
            self.invert_image = getattr(self, 'invert_image', False)
            self.use_dagam_normalization = getattr(self, 'use_dagam_normalization', False)


    def decode_image(self, image_data: Union[str, bytes]) -> np.ndarray:
        """
        Decode image from various formats

        Args:
            image_data: Base64 encoded string, bytes, or file path

        Returns:
            numpy array of image
        """
        try:
            if isinstance(image_data, str):
                # Check if it's a file path
                if not image_data.startswith('data:') and '/' in image_data or '\\' in image_data:
                    image = Image.open(image_data)
                    return np.array(image)

                # Remove data URL prefix if present
                if ',' in image_data:
                    image_data = image_data.split(',')[1]

                img_bytes = base64.b64decode(image_data)
            else:
                img_bytes = image_data

            image = Image.open(io.BytesIO(img_bytes))
            return np.array(image)

        except Exception as e:
            raise ValueError(f"Error decoding image: {str(e)}")

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale"""
        if len(image.shape) == 2:
            return image

        if image.shape[2] == 4:  # RGBA
            return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.shape[2] == 3:  # RGB
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        return image

    def deskew_image(self, image: np.ndarray) -> np.ndarray:
        """
        Correct rotation/skew in signature.

        Critical for graph-based models where stroke angles and connections
        define the graph structure. A 5° tilt can significantly change
        the graph topology!

        Args:
            image: Grayscale image

        Returns:
            Deskewed image
        """
        # Find all signature pixels (dark pixels)
        coords = np.column_stack(np.where(image < 128))

        if len(coords) == 0:
            return image

        # Get rotation angle using minimum area rectangle
        try:
            angle = cv2.minAreaRect(coords)[-1]

            # Adjust angle based on quadrant
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle

            # Only correct if angle is significant but not too extreme
            if abs(angle) < 0.3 or abs(angle) > 15:
                return image

            # Rotate the image
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)

            # Calculate new bounding box size to avoid cropping
            cos_val = np.abs(M[0, 0])
            sin_val = np.abs(M[0, 1])
            new_w = int((h * sin_val) + (w * cos_val))
            new_h = int((h * cos_val) + (w * sin_val))

            # Adjust rotation matrix for translation
            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]

            # Use white background for rotation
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

        Uses bilateral filter which preserves edges better than Gaussian blur,
        followed by gentle morphological operations.
        """
        # Bilateral filter preserves edges while smoothing noise
        denoised = cv2.bilateralFilter(image, 5, 50, 50)

        # Gentle morphological opening to remove small noise
        # Use elliptical kernel for smoother results
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)

        return denoised

    def normalize_bg(self, image: np.ndarray, target_bg_value: int = 255) -> np.ndarray:
        """
        Normalize background to pure white, preserving signature strokes.

        This removes background artifacts that could bias the model:
        - Scanner grain/texture (genuine images often have this)
        - Off-white/creamy backgrounds
        - Uneven illumination

        Without this, the model may learn to distinguish genuine vs forged
        based on background characteristics rather than signature features.

        Args:
            image: Grayscale image (numpy array)
            target_bg_value: Target background intensity (255 = white)

        Returns:
            Image with normalized background
        """
        # Step 1: First identify signature pixels using Otsu's threshold
        # This prevents us from modifying signature strokes
        _, signature_mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Dilate the signature mask slightly to protect edges
        dilate_kernel = np.ones((3, 3), np.uint8)
        signature_mask = cv2.dilate(signature_mask, dilate_kernel, iterations=1)

        # Step 2: Estimate background using morphological opening
        # Use adaptive kernel size based on image dimensions
        min_dim = min(image.shape[:2])
        kernel_size = max(15, min(31, min_dim // 10))  # Smaller, adaptive kernel
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        background = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

        # Step 3: Smooth the background estimate
        background = cv2.GaussianBlur(background, (15, 15), 0)

        # Step 4: Ensure background estimate is reasonable (not too dark)
        # The background should be mostly bright - if it's dark, use percentile
        bg_min_threshold = 180  # Minimum reasonable background value
        background = np.maximum(background, bg_min_threshold)

        # Step 5: Calculate correction factor with conservative limits
        background_float = background.astype(np.float32)
        correction = target_bg_value / background_float

        # Limit correction factor to prevent washing out features
        correction = np.clip(correction, 0.8, 1.5)

        # Step 6: Apply correction only to background, preserve signature
        corrected = image.astype(np.float32) * correction
        corrected = np.clip(corrected, 0, 255).astype(np.uint8)

        # Step 7: Restore original signature pixels (don't modify them)
        corrected = np.where(signature_mask > 0, image, corrected)

        return corrected

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)

    def binarize_image(self, image: np.ndarray) -> np.ndarray:
        """Apply Otsu's thresholding for binarization"""
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invert if background is dark (signature should be dark on white)
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        return binary

    def skeletonize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Extract signature skeleton for graph construction.

        Returns 1-pixel wide centerlines of strokes.
        Essential for graph attention models where strokes become graph edges.

        Args:
            image: Grayscale or binary image (dark signature on white background)

        Returns:
            Skeletonized image (thin strokes, white background)
        """
        # Ensure binary (signature is dark on white)
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        _, binary = cv2.threshold(
            image, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Try to use cv2.ximgproc.thinning if available (faster)
        try:
            skeleton = cv2.ximgproc.thinning(binary)
        except AttributeError:
            # Fall back to manual skeletonization
            skeleton = self._manual_skeletonize(binary)

        # Convert back to white background (skeleton is dark)
        return 255 - skeleton

    def _manual_skeletonize(self, binary: np.ndarray) -> np.ndarray:
        """
        Manual skeletonization using morphological operations.
        Fallback when cv2.ximgproc is not available.
        """
        skeleton = np.zeros_like(binary)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

        temp = binary.copy()
        max_iterations = 1000  # Safety limit
        iteration = 0

        while iteration < max_iterations:
            eroded = cv2.erode(temp, element)
            opened = cv2.dilate(eroded, element)
            temp_skeleton = cv2.subtract(temp, opened)
            skeleton = cv2.bitwise_or(skeleton, temp_skeleton)
            temp = eroded.copy()

            if cv2.countNonZero(temp) == 0:
                break
            iteration += 1

        return skeleton

    def normalize_stroke_width_image(self, image: np.ndarray, target_width: int = 2) -> np.ndarray:
        """
        Normalize stroke width for consistent graph edges.

        Skeletonizes the signature and dilates to a uniform width.
        This helps make the model invariant to pen pressure and writing instrument.

        Args:
            image: Grayscale image (dark signature on white background)
            target_width: Target stroke width in pixels

        Returns:
            Image with normalized stroke width
        """
        # First get skeleton
        skeleton_img = self.skeletonize_image(image)

        # Invert to get black skeleton on white
        skeleton = 255 - skeleton_img

        # Dilate to target width
        kernel_size = target_width
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        dilated = cv2.dilate(skeleton, kernel)

        # Return with white background
        return 255 - dilated

    def crop_to_signature(self, image: np.ndarray, padding: int = 10) -> np.ndarray:
        """
        Crop to signature content only, removing excess borders.

        Handles both normal (dark on white) and inverted (white on dark) images.
        """
        # Handle both normal and inverted images
        if np.mean(image) > 127:
            # White background - invert to find dark signature
            mask = 255 - image
        else:
            # Dark background - use as is
            mask = image

        # Threshold to binary mask
        _, mask = cv2.threshold(mask, 30, 255, cv2.THRESH_BINARY)

        # Find signature content
        coords = cv2.findNonZero(mask)

        if coords is None or len(coords) == 0:
            return image  # Return original if no content found

        x, y, w, h = cv2.boundingRect(coords)

        # Add padding safely
        x = max(0, x - padding)
        y = max(0, y - padding)
        h_end = min(image.shape[0], y + h + 2 * padding)
        w_end = min(image.shape[1], x + w + 2 * padding)

        return image[y:h_end, x:w_end]

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size while maintaining aspect ratio.
        Centers the signature on a canvas with explicit padding tracking.

        For DaGAM (inverted): Uses BLACK canvas (strokes are white)
        For others: Uses WHITE canvas (strokes are dark)
        """
        h, w = image.shape[:2]
        target_h, target_w = self.target_size

        # Calculate scaling factor to fit within target (with margin)
        scale = min(target_w / w, target_h / h) * 0.85

        # Ensure minimum dimensions of 1 pixel
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        # Resize using cv2 for better control (INTER_AREA for downscaling)
        if scale < 1:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # Create canvas - BLACK for DaGAM (inverted), WHITE for others
        if getattr(self, 'invert_image', False):
            # DaGAM: Black canvas (0) for inverted images
            canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        else:
            # Standard: White canvas (255) for normal images
            canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255

        # Center the signature on canvas with explicit offset tracking
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        return canvas

    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize pixel values to [0, 1] range"""
        return image.astype(np.float32) / 255.0

    def normalize_image_dagam(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize pixel values to [-1, 1] range for DaGAM-Trans.

        This centers the data around 0 which helps gradient flow in transformers.
        Equivalent to: (x / 255.0 - 0.5) / 0.5 = (x - 127.5) / 127.5
        """
        if image.max() > 1:
            # Image is in [0, 255] range
            image = image.astype(np.float32) / 255.0
        # Now convert from [0, 1] to [-1, 1]
        return (image - 0.5) / 0.5

    def preprocess(
        self,
        image_data: Union[str, bytes, np.ndarray],
        debug_visualizer=None,
        debug_info=None,
        signature_type: str = "new"
    ) -> np.ndarray:
        """
        Complete preprocessing pipeline

        Args:
            image_data: Base64 encoded image, file path, or numpy array
            debug_visualizer: Optional DebugVisualizer instance for logging
            debug_info: Optional DebugInfo instance for storing debug data
            signature_type: Identifier for this signature (e.g., "new", "reference_0")

        Returns:
            Preprocessed numpy array ready for model (height, width), float32, [0, 1]
        """
        # Decode if necessary
        if isinstance(image_data, (str, bytes)):
            image = self.decode_image(image_data)
        else:
            image = image_data.copy()

        # Log original image
        if debug_visualizer and debug_info:
            debug_visualizer.log_preprocessing_step(
                debug_info, "00_original", image, signature_type,
                {"source_type": type(image_data).__name__}
            )

        # Convert to grayscale
        if self.grayscale:
            image = self.to_grayscale(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "01_grayscale", image, signature_type
                )

        # Deskew (critical for graph models - must be early in pipeline)
        if self.deskew:
            image = self.deskew_image(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "01b_deskewed", image, signature_type,
                    {"info": "Rotation/skew corrected"}
                )

        # Denoise
        if self.denoise:
            image = self.remove_noise(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "02_denoised", image, signature_type
                )

        # Normalize background to pure white (removes scanner grain bias)
        if self.normalize_background:
            image = self.normalize_bg(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "02b_bg_normalized", image, signature_type,
                    {"info": "Background normalized to pure white to remove bias"}
                )

        # DaGAM-specific: Invert image so strokes are white (high values) on black
        # Must happen BEFORE contrast enhance (CLAHE) for correct results
        if getattr(self, 'invert_image', False):
            image = 255 - image
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "02c_inverted", image, signature_type,
                    {"info": "Inverted for DaGAM (strokes white on black)"}
                )

        # Enhance contrast (after inversion for DaGAM)
        if self.contrast_enhance:
            image = self.enhance_contrast(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "03_contrast_enhanced", image, signature_type
                )

        # Binarize
        if self.binarize:
            image = self.binarize_image(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "04_binarized", image, signature_type,
                    {"warning": "Binarization may destroy discriminative features!"}
                )

        # Skeletonize (essential for graph models - extracts stroke centerlines)
        if self.skeletonize:
            image = self.skeletonize_image(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "04b_skeletonized", image, signature_type,
                    {"info": "Skeleton extracted for graph construction"}
                )

        # Normalize stroke width (optional - for graph models)
        if self.normalize_stroke_width:
            image = self.normalize_stroke_width_image(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "04c_stroke_normalized", image, signature_type,
                    {"info": "Stroke width normalized"}
                )

        # Remove borders / crop to content
        if self.remove_borders:
            image = self.crop_to_signature(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "05_cropped", image, signature_type
                )

        # Resize to target size (only if resize=True)
        if self.resize:
            image = self.resize_image(image)
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "06_resized", image, signature_type,
                    {"target_size": self.target_size}
                )
        else:
            if debug_visualizer and debug_info:
                debug_visualizer.log_preprocessing_step(
                    debug_info, "06_no_resize", image, signature_type,
                    {"info": "Resize disabled (FCN mode)"}
                )


        # Normalize
        if self.normalize:
            if getattr(self, 'use_dagam_normalization', False):
                # DaGAM normalization: [-1, 1] range for proper gradient flow
                image = self.normalize_image_dagam(image)
                if debug_visualizer and debug_info:
                    debug_visualizer.log_preprocessing_step(
                        debug_info, "07_normalized_dagam", image, signature_type,
                        {"range": "[-1, 1]"}
                    )
            else:
                image = self.normalize_image(image)
                if debug_visualizer and debug_info:
                    debug_visualizer.log_preprocessing_step(
                        debug_info, "07_normalized", image, signature_type,
                        {"range": "[0, 1]"}
                    )

        return image

    def preprocess_to_tensor(
        self,
        image_data: Union[str, bytes, np.ndarray],
        device: Optional[torch.device] = None,
        debug_visualizer=None,
        debug_info=None,
        signature_type: str = "new"
    ) -> torch.Tensor:
        """
        Preprocess image and convert to PyTorch tensor

        Args:
            image_data: Image data in any supported format
            device: Target device for tensor
            debug_visualizer: Optional DebugVisualizer instance for logging
            debug_info: Optional DebugInfo instance for storing debug data
            signature_type: Identifier for this signature

        Returns:
            Tensor of shape (1, 1, height, width)
        """
        processed = self.preprocess(
            image_data,
            debug_visualizer=debug_visualizer,
            debug_info=debug_info,
            signature_type=signature_type
        )
        tensor = torch.from_numpy(processed).unsqueeze(0).unsqueeze(0)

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
        Validate image format and size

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
            if img.format.lower() not in allowed_formats:
                raise ValueError(f"Unsupported format: {img.format}. Allowed: {allowed_formats}")

            return True

        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Image validation failed: {str(e)}")



class DaGAMPreprocessor:
    """
    Specialized preprocessor for DaGAM-Trans model.

    Implements preprocessing as described in signature verification papers:
    1. Background removal and normalization
    2. Signature localization and cropping
    3. Stroke width normalization (morphological)
    4. Size normalization maintaining aspect ratio
    5. Intensity normalization

    Reference: DaGAM-Trans paper preprocessing pipeline
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),  # Standard transformer input
        normalize_strokes: bool = False,  # Can hurt performance, disabled by default
        remove_noise: bool = True,
        normalize_intensity: bool = True,
        invert: bool = False  # Keep signature dark on light for consistency
    ):
        """
        Initialize DaGAM preprocessor.

        Args:
            target_size: Target (height, width) for output
            normalize_strokes: Whether to normalize stroke width
            remove_noise: Whether to apply noise removal
            normalize_intensity: Whether to normalize intensity range
            invert: Whether to invert image (signature white on black)
        """
        self.target_size = target_size
        self.normalize_strokes = normalize_strokes
        self.remove_noise = remove_noise
        self.normalize_intensity = normalize_intensity
        self.invert = invert

        # Base preprocessor for image loading
        self.base_preprocessor = SignaturePreprocessor(
            target_size=target_size,
            resize=False,  # We'll handle resize ourselves
            grayscale=True,
            normalize=False,  # We'll normalize at the end
            denoise=False,  # We'll handle denoising ourselves
            binarize=False,
            contrast_enhance=False,
            remove_borders=False  # We'll handle this ourselves
        )

    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert to grayscale if needed."""
        if len(image.shape) == 2:
            return image
        if image.shape[2] == 4:  # RGBA
            return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.shape[2] == 3:  # RGB
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    def _remove_background(self, image: np.ndarray) -> np.ndarray:
        """
        Remove background using adaptive thresholding and morphological operations.

        This preserves signature details while removing artifacts.
        """
        # Adaptive thresholding for varying illumination
        block_size = max(11, min(image.shape) // 10)
        if block_size % 2 == 0:
            block_size += 1

        binary = cv2.adaptiveThreshold(
            image, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size, 10
        )

        # Remove small noise components
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # Find connected components and keep largest ones (signature)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        if num_labels > 1:
            # Sort by area (excluding background label 0)
            total_area = binary.shape[0] * binary.shape[1]

            # Keep components that are reasonably sized (> 0.1% of image)
            min_area = total_area * 0.001
            mask = np.zeros_like(binary)

            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] > min_area:
                    mask[labels == i] = 255

            binary = mask

        return binary

    def _localize_signature(self, image: np.ndarray, binary: np.ndarray) -> np.ndarray:
        """
        Localize and crop to signature bounding box.

        Args:
            image: Grayscale image
            binary: Binary mask of signature

        Returns:
            Cropped image around signature
        """
        # Find bounding box
        coords = cv2.findNonZero(binary)
        if coords is None:
            return image

        x, y, w, h = cv2.boundingRect(coords)

        # Add padding (10% of dimensions)
        pad_x = max(10, int(w * 0.1))
        pad_y = max(10, int(h * 0.1))

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image.shape[1], x + w + pad_x)
        y2 = min(image.shape[0], y + h + pad_y)

        return image[y1:y2, x1:x2]

    def _normalize_stroke_width(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize stroke width using morphological skeletonization.

        This helps make the model invariant to pen pressure and writing instrument.
        """
        # Binarize
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invert if background is dark
        if np.mean(binary) > 127:
            binary = 255 - binary

        # Skeletonize using manual method (more portable)
        skeleton = self._manual_skeleton(binary)

        # Dilate to restore some stroke width (uniform width)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        normalized = cv2.dilate(skeleton, kernel, iterations=1)

        # Blend with original to preserve some variation
        alpha = 0.7
        result = cv2.addWeighted(
            normalized.astype(np.float32), alpha,
            (255 - image).astype(np.float32), 1 - alpha,
            0
        )

        return np.clip(result, 0, 255).astype(np.uint8)

    def _manual_skeleton(self, binary: np.ndarray) -> np.ndarray:
        """
        Manual skeletonization using morphological operations.
        """
        skeleton = np.zeros_like(binary)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

        temp = binary.copy()
        max_iterations = 1000  # Safety limit
        iteration = 0

        while iteration < max_iterations:
            eroded = cv2.erode(temp, element)
            opened = cv2.dilate(eroded, element)
            temp_skeleton = cv2.subtract(temp, opened)
            skeleton = cv2.bitwise_or(skeleton, temp_skeleton)
            temp = eroded.copy()

            if cv2.countNonZero(temp) == 0:
                break
            iteration += 1

        return skeleton

    def _resize_maintain_aspect(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size while maintaining aspect ratio.
        Pads with white (or black if inverted) to fill remaining space.
        """
        h, w = image.shape[:2]
        target_h, target_w = self.target_size

        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # Create canvas (white background by default)
        if self.invert:
            canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        else:
            canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255

        # Center the signature
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        return canvas

    def _normalize_intensity(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize intensity to [0, 1] range with proper scaling.
        """
        # Convert to float
        img_float = image.astype(np.float32)

        # Robust normalization using percentiles to handle outliers
        p2, p98 = np.percentile(img_float, [2, 98])

        if p98 - p2 > 0:
            normalized = (img_float - p2) / (p98 - p2)
        else:
            normalized = img_float / 255.0

        return np.clip(normalized, 0, 1)

    def preprocess(self, image_data: Union[str, bytes, np.ndarray]) -> np.ndarray:
        """
        Full preprocessing pipeline for DaGAM-Trans.

        Args:
            image_data: Image as file path, base64, or numpy array

        Returns:
            Preprocessed image as float32 array in [0, 1] range
            Shape: (target_height, target_width)
        """
        # Load and convert to grayscale
        if isinstance(image_data, (str, bytes)):
            image = self.base_preprocessor.decode_image(image_data)
        else:
            image = image_data.copy()

        image = self._to_grayscale(image)

        # Remove background and get binary mask
        if self.remove_noise:
            binary = self._remove_background(image)
            # Localize signature
            image = self._localize_signature(image, binary)

        # Normalize stroke width (optional - can hurt performance)
        if self.normalize_strokes:
            try:
                image = self._normalize_stroke_width(image)
            except Exception as e:
                logger.warning(f"Stroke normalization failed: {e}")

        # Invert if needed (signature white on black)
        if self.invert:
            image = 255 - image

        # Resize maintaining aspect ratio
        image = self._resize_maintain_aspect(image)

        # Normalize intensity
        if self.normalize_intensity:
            image = self._normalize_intensity(image)
        else:
            image = image.astype(np.float32) / 255.0

        return image.astype(np.float32)

    def preprocess_to_tensor(
        self,
        image_data: Union[str, bytes, np.ndarray],
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Preprocess and convert to PyTorch tensor.

        Args:
            image_data: Image data
            device: Target device

        Returns:
            Tensor of shape (1, 1, H, W)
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

