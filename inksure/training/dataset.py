"""
Signature Dataset Classes for Training
Supports CEDAR, GPDS, and BHSig260 dataset formats
"""
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, List, Optional, Callable
from loguru import logger
import random
import cv2


class SignaturePreprocessorLight:
    """
    Lightweight preprocessor for training that matches serving preprocessing.
    Uses the same pipeline to ensure consistency between training and inference.

    IMPORTANT: Binarization destroys discriminative features!
    - With binarize=True: genuine-forged similarity = 0.999 (BROKEN)
    - With binarize=False: genuine-forged similarity = 0.29 (CORRECT)
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (155, 220),
        denoise: bool = True,
        contrast_enhance: bool = False,  # DISABLED - destroys stroke intensity
        binarize: bool = False,  # DISABLED - destroys discriminative features!
        remove_borders: bool = True,
        normalize_background: bool = False  # DISABLED - causes 1.0 similarity for all pairs!
    ):
        self.target_size = target_size
        self.denoise = denoise
        self.contrast_enhance = contrast_enhance
        self.binarize = binarize
        self.remove_borders = remove_borders
        self.normalize_background = normalize_background

    def normalize_bg(self, image: np.ndarray, target_bg_value: int = 255) -> np.ndarray:
        """
        Normalize background to pure white, preserving signature strokes.

        This removes background artifacts that could bias the model:
        - Scanner grain/texture (genuine images often have this)
        - Off-white/creamy backgrounds
        - Uneven illumination
        """
        # Step 1: First identify signature pixels using Otsu's threshold
        _, signature_mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Dilate the signature mask slightly to protect edges
        dilate_kernel = np.ones((3, 3), np.uint8)
        signature_mask = cv2.dilate(signature_mask, dilate_kernel, iterations=1)

        # Step 2: Estimate background with adaptive kernel size
        min_dim = min(image.shape[:2])
        kernel_size = max(15, min(31, min_dim // 10))
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        background = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

        # Step 3: Smooth and ensure minimum background value
        background = cv2.GaussianBlur(background, (15, 15), 0)
        background = np.maximum(background, 180)  # Minimum reasonable background

        # Step 4: Calculate and limit correction factor
        correction = target_bg_value / background.astype(np.float32)
        correction = np.clip(correction, 0.8, 1.5)

        # Step 5: Apply correction
        corrected = image.astype(np.float32) * correction
        corrected = np.clip(corrected, 0, 255).astype(np.uint8)

        # Step 6: Restore original signature pixels
        corrected = np.where(signature_mask > 0, image, corrected)

        return corrected

    def process(self, image: np.ndarray) -> np.ndarray:
        """Process image through the same pipeline as serving"""
        # Ensure grayscale
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # Denoise
        if self.denoise:
            image = cv2.GaussianBlur(image, (3, 3), 0)
            kernel = np.ones((2, 2), np.uint8)
            image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)

        # Normalize background to remove scanner grain bias
        if self.normalize_background:
            image = self.normalize_bg(image)

        # Contrast enhancement (CLAHE)
        if self.contrast_enhance:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            image = clahe.apply(image)

        # Binarization
        if self.binarize:
            _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if np.mean(image) < 127:
                image = cv2.bitwise_not(image)

        # Crop to signature content
        if self.remove_borders:
            coords = cv2.findNonZero(cv2.bitwise_not(image))
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                padding = 10
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(image.shape[1] - x, w + 2 * padding)
                h = min(image.shape[0] - y, h + 2 * padding)
                image = image[y:y+h, x:x+w]

        # Resize to target while maintaining aspect ratio
        h, w = image.shape[:2]
        target_h, target_w = self.target_size
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # Center on white canvas
        canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        # Normalize to [0, 1]
        return canvas.astype(np.float32) / 255.0


class SignaturePairDataset(Dataset):
    """
    Dataset for signature pairs (genuine-genuine and genuine-forged)

    Expected directory structure:
    dataset/
        train/
            person_001/
                genuine_1.png
                genuine_2.png
                forged_1.png
                forged_2.png
            person_002/
                ...
    """

    def __init__(
        self,
        data_dir: str,
        target_size: Tuple[int, int] = (155, 220),
        transform: Optional[Callable] = None,
        augment: bool = False,
        use_preprocessing: bool = True  # Use same preprocessing as serving
    ):
        """
        Initialize dataset

        Args:
            data_dir: Path to dataset directory
            target_size: Target image size (height, width)
            transform: Optional transform function
            augment: Enable data augmentation
            use_preprocessing: Use full preprocessing pipeline (recommended)
        """
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.transform = transform
        self.augment = augment
        self.use_preprocessing = use_preprocessing
        self.pairs: List[Tuple[Path, Path]] = []
        self.labels: List[int] = []

        # Initialize preprocessor
        if use_preprocessing:
            self.preprocessor = SignaturePreprocessorLight(
                target_size=target_size,
                denoise=True,
                contrast_enhance=False,  # DISABLED - destroys stroke intensity
                binarize=False,  # DISABLED - destroys discriminative features!
                remove_borders=True,
                normalize_background=True  # NEW: removes scanner grain bias
            )
        else:
            self.preprocessor = None

        self._load_pairs()

    def _load_pairs(self):
        """Load all signature pairs with labels"""
        logger.info(f"Loading signature pairs from: {self.data_dir}")

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.data_dir}")

        person_dirs = list(self.data_dir.glob("person_*"))

        if not person_dirs:
            logger.warning(f"No person directories found in {self.data_dir}")
            return

        for person_dir in person_dirs:
            genuine_files = sorted(person_dir.glob("genuine_*.png"))
            forged_files = sorted(person_dir.glob("forged_*.png"))

            # Genuine-Genuine pairs (similar = 1)
            for i in range(len(genuine_files)):
                for j in range(i + 1, len(genuine_files)):
                    self.pairs.append((genuine_files[i], genuine_files[j]))
                    self.labels.append(1)

            # Genuine-Forged pairs (dissimilar = 0)
            for genuine in genuine_files:
                for forged in forged_files:
                    self.pairs.append((genuine, forged))
                    self.labels.append(0)

        logger.info(f"Loaded {len(self.pairs)} signature pairs")
        similar = sum(self.labels)
        logger.info(f"  - Similar pairs (genuine-genuine): {similar}")
        logger.info(f"  - Dissimilar pairs (genuine-forged): {len(self.labels) - similar}")
        logger.info(f"  - Using preprocessing: {self.use_preprocessing}")

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_and_process_image(self, path: Path) -> np.ndarray:
        """Load and process a single image"""
        img = Image.open(path).convert('L')  # Convert to grayscale
        img_array = np.array(img)

        if self.preprocessor is not None:
            # Use full preprocessing pipeline (same as serving)
            return self.preprocessor.process(img_array)
        else:
            # Simple resize only (legacy behavior)
            img = img.resize((self.target_size[1], self.target_size[0]), Image.LANCZOS)
            return np.array(img).astype(np.float32) / 255.0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a signature pair

        Returns:
            Tuple of (img1_tensor, img2_tensor, label_tensor)
        """
        img1_path, img2_path = self.pairs[idx]
        label = self.labels[idx]

        # Load and process images
        img1 = self._load_and_process_image(img1_path)
        img2 = self._load_and_process_image(img2_path)

        # Apply transform if provided
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        # Convert to tensors (add channel dimension)
        img1_tensor = torch.from_numpy(img1).unsqueeze(0)
        img2_tensor = torch.from_numpy(img2).unsqueeze(0)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return img1_tensor, img2_tensor, label_tensor


class SignatureDataset(Dataset):
    """
    Dataset for individual signatures (for embedding extraction)
    """

    def __init__(
        self,
        data_dir: str,
        target_size: Tuple[int, int] = (155, 220),
        transform: Optional[Callable] = None
    ):
        """
        Initialize dataset

        Args:
            data_dir: Path to dataset directory
            target_size: Target image size (height, width)
            transform: Optional transform function
        """
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.transform = transform
        self.images: List[Path] = []
        self.labels: List[str] = []  # person_id
        self.is_genuine: List[bool] = []

        self._load_images()

    def _load_images(self):
        """Load all signature images"""
        logger.info(f"Loading signatures from: {self.data_dir}")

        for person_dir in self.data_dir.glob("person_*"):
            person_id = person_dir.name

            for img_path in person_dir.glob("*.png"):
                self.images.append(img_path)
                self.labels.append(person_id)
                self.is_genuine.append(img_path.name.startswith("genuine"))

        logger.info(f"Loaded {len(self.images)} signature images")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, bool]:
        """
        Get a signature

        Returns:
            Tuple of (image_tensor, person_id, is_genuine)
        """
        img_path = self.images[idx]

        img = Image.open(img_path).convert('L')
        img = img.resize((self.target_size[1], self.target_size[0]), Image.LANCZOS)
        img_array = np.array(img).astype(np.float32) / 255.0

        if self.transform:
            img_array = self.transform(img_array)

        img_tensor = torch.from_numpy(img_array).unsqueeze(0)

        return img_tensor, self.labels[idx], self.is_genuine[idx]


class BalancedPairSampler:
    """
    Sampler that ensures balanced genuine and forged pairs in each batch
    """

    def __init__(
        self,
        dataset: SignaturePairDataset,
        batch_size: int,
        shuffle: bool = True
    ):
        """
        Initialize sampler

        Args:
            dataset: SignaturePairDataset instance
            batch_size: Batch size (should be even)
            shuffle: Whether to shuffle pairs
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Separate indices by label
        self.genuine_indices = [i for i, l in enumerate(dataset.labels) if l == 1]
        self.forged_indices = [i for i, l in enumerate(dataset.labels) if l == 0]

    def __iter__(self):
        """Yield balanced batch indices"""
        if self.shuffle:
            random.shuffle(self.genuine_indices)
            random.shuffle(self.forged_indices)

        half_batch = self.batch_size // 2

        genuine_batches = [
            self.genuine_indices[i:i + half_batch]
            for i in range(0, len(self.genuine_indices), half_batch)
        ]
        forged_batches = [
            self.forged_indices[i:i + half_batch]
            for i in range(0, len(self.forged_indices), half_batch)
        ]

        # Combine batches
        for g_batch, f_batch in zip(genuine_batches, forged_batches):
            batch = g_batch + f_batch
            if self.shuffle:
                random.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return min(
            len(self.genuine_indices) // (self.batch_size // 2),
            len(self.forged_indices) // (self.batch_size // 2)
        )

