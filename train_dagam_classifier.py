#!/usr/bin/env python3
"""
DaGAM-Trans Single-Image Classifier Training Script (Production-Ready)

Trains the DaGAMTransPaper classifier using single-image classification as per the paper:
"DaGAM-Trans: Dual graph attention module-based transformer for
offline signature forgery detection"

Paper Approach:
- Input: Single signature image
- Output: {genuine=1, forged=0}
- Loss: Cross-entropy
- Method: Direct classification (NOT Siamese/pairwise)

Key Preprocessing (CRITICAL for learning):
- Invert images: strokes become WHITE on BLACK background
- Apply CLAHE contrast enhancement
- Normalize to [-1, 1] range

Usage:
    python train_dagam_classifier.py --epochs 100 --batch-size 32
    python train_dagam_classifier.py --model-size large --epochs 200
"""
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from loguru import logger
from PIL import Image
import random
import time
import cv2

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import from new modular structure - use the working DaGAMTransPaper model
from inksure.models.classifier import DaGAMTransPaper
from inksure.config import Settings


class SignatureClassificationDataset(Dataset):
    """
    Dataset for DaGAM single-image classifier training (Paper's approach)

    Returns (image, label) tuples where:
    - label = 1: genuine signature
    - label = 0: forged signature

    CRITICAL Preprocessing for DaGAM-Trans (matches train_dagam_paper.py):
    1. Crop to content using Otsu threshold
    2. Invert images: strokes are WHITE on BLACK background
    3. Apply CLAHE contrast enhancement
    4. Resize to 224x224 with black canvas
    5. Normalize to [-1, 1] range
    """

    def __init__(
        self,
        data_dir: str,
        target_size: Tuple[int, int] = (224, 224),
        augment: bool = True,
        is_training: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.augment = augment and is_training
        self.is_training = is_training
        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Load individual signature images with labels"""
        persons = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])

        genuine_count = 0
        forged_count = 0

        for person_dir in persons:
            for sig_path in person_dir.glob("genuine_*.png"):
                self.samples.append({'path': str(sig_path), 'label': 1})
                genuine_count += 1

            for sig_path in person_dir.glob("forged_*.png"):
                self.samples.append({'path': str(sig_path), 'label': 0})
                forged_count += 1

        logger.info(f"Loaded {genuine_count} genuine, {forged_count} forged from {len(persons)} persons")

        if self.is_training:
            random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocessing for DaGAM-Trans - matches train_dagam_paper.py exactly.

        Key steps:
        1. Crop to content
        2. INVERT (strokes white on black)
        3. CLAHE contrast enhancement
        4. Resize with black canvas
        5. Normalize to [-1, 1]
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Crop to content using Otsu threshold
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)

        if coords is not None and len(coords) > 0:
            x, y, w, h = cv2.boundingRect(coords)
            pad = 15
            x, y = max(0, x - pad), max(0, y - pad)
            w = min(image.shape[1] - x, w + 2 * pad)
            h = min(image.shape[0] - y, h + 2 * pad)
            image = image[y:y+h, x:x+w]

        # CRITICAL: Invert so strokes are white (high values) on black background
        image = 255 - image

        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = clahe.apply(image)

        # Resize maintaining aspect ratio
        th, tw = self.target_size
        oh, ow = image.shape
        scale = min(tw / ow, th / oh) * 0.85
        nw, nh = max(1, int(ow * scale)), max(1, int(oh * scale))

        resized = cv2.resize(image, (nw, nh),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

        # Center on BLACK canvas (since we inverted, background is now black)
        canvas = np.zeros((th, tw), dtype=np.uint8)
        yo, xo = (th - nh) // 2, (tw - nw) // 2
        canvas[yo:yo+nh, xo:xo+nw] = resized

        # Normalize to [-1, 1] range
        image_float = canvas.astype(np.float32) / 255.0
        image_float = (image_float - 0.5) / 0.5  # Range [-1, 1]

        return image_float

    def _apply_augmentation(self, img: np.ndarray) -> np.ndarray:
        """Augmentation for images in [-1, 1] range."""
        if not self.augment:
            return img

        h, w = img.shape[:2]

        # Random rotation (±8 degrees)
        if random.random() < 0.3:
            angle = random.uniform(-8, 8)
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)

        # Random brightness/contrast
        if random.random() < 0.4:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-0.15, 0.15)
            img = np.clip(alpha * img + beta, -1, 1)

        # Random noise
        if random.random() < 0.2:
            noise = np.random.normal(0, 0.05, img.shape)
            img = np.clip(img + noise, -1, 1)

        return img.astype(np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = cv2.imread(sample['path'], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not load: {sample['path']}")

        # Use the exact same preprocessing as train_dagam_paper.py
        img_processed = self.preprocess(img)

        # Apply augmentation
        if self.augment:
            img_processed = self._apply_augmentation(img_processed)

        tensor = torch.from_numpy(img_processed).float().unsqueeze(0)
        label = torch.tensor(sample['label'], dtype=torch.long)

        return tensor, label


def train_epoch(
    model: DaGAMTransPaper,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = True
) -> Dict[str, float]:
    """Train for one epoch with single-image inputs"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.long().to(device)

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 20 == 0:
            logger.info(
                f"  Batch [{batch_idx + 1}/{len(train_loader)}] | "
                f"Loss: {loss.item():.4f} | Acc: {correct/total:.2%}"
            )

    return {
        'loss': total_loss / len(train_loader),
        'accuracy': correct / total
    }


def validate(
    model: DaGAMTransPaper,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """Validate model with single-image inputs"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.long().to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of genuine

    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # True positives, false positives, etc.
    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    tn = ((all_preds == 0) & (all_labels == 0)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # False Acceptance Rate (FAR) and False Rejection Rate (FRR)
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0

    # Probability separation (key metric for learning quality)
    genuine_probs = all_probs[all_labels == 1]
    forged_probs = all_probs[all_labels == 0]
    separation = abs(genuine_probs.mean() - forged_probs.mean()) if len(genuine_probs) > 0 and len(forged_probs) > 0 else 0
    genuine_prob_mean = genuine_probs.mean() if len(genuine_probs) > 0 else 0
    forged_prob_mean = forged_probs.mean() if len(forged_probs) > 0 else 0

    return {
        'loss': total_loss / len(val_loader),
        'accuracy': correct / total,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'far': far,
        'frr': frr,
        'separation': separation,
        'genuine_prob': genuine_prob_mean,
        'forged_prob': forged_prob_mean
    }


def evaluate_on_test(
    model: DaGAMTransPaper,
    test_dir: str,
    target_size: Tuple[int, int],
    batch_size: int,
    num_workers: int,
    device: torch.device
) -> Dict[str, float]:
    """
    Evaluate model on test set

    Args:
        model: Trained DaGAMTransPaper
        test_dir: Test data directory
        target_size: Image target size
        batch_size: Batch size for evaluation
        num_workers: Data loader workers
        device: Device to run evaluation on

    Returns:
        Dictionary with test metrics
    """
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATING ON TEST SET")
    logger.info("=" * 70)

    # Create test dataset with DaGAM preprocessing
    test_dataset = SignatureClassificationDataset(
        test_dir, target_size, augment=False, is_training=False
    )

    if len(test_dataset) == 0:
        logger.warning(f"No test samples found in {test_dir}")
        return {}

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    logger.info(f"Test samples: {len(test_dataset)}")

    # Evaluate
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.long().to(device)

            logits = model(images)  # Single image input (paper's approach)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of genuine

            if (batch_idx + 1) % 10 == 0:
                logger.info(f"  Evaluated [{batch_idx + 1}/{len(test_loader)}] batches")

    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Confusion matrix values
    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    tn = ((all_preds == 0) & (all_labels == 0)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    accuracy = correct / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # FAR and FRR
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0

    # Equal Error Rate approximation (threshold where FAR = FRR)
    eer = (far + frr) / 2  # Simplified approximation

    metrics = {
        'loss': total_loss / len(test_loader),
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'far': far,
        'frr': frr,
        'eer': eer,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }

    # Log results
    logger.info("\nTest Results:")
    logger.info("-" * 50)
    logger.info(f"  Accuracy:  {accuracy:.4f} ({correct}/{total})")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    logger.info(f"  FAR:       {far:.4f} (False Acceptance Rate)")
    logger.info(f"  FRR:       {frr:.4f} (False Rejection Rate)")
    logger.info(f"  EER:       {eer:.4f} (Equal Error Rate approx)")
    logger.info("\nConfusion Matrix:")
    logger.info(f"  TP (Genuine correct):   {tp}")
    logger.info(f"  TN (Forged correct):    {tn}")
    logger.info(f"  FP (Forged as genuine): {fp}")
    logger.info(f"  FN (Genuine as forged): {fn}")
    logger.info("=" * 70)

    return metrics


def train_classifier(
    train_dir: str,
    val_dir: str,
    model_size: str = "base",
    epochs: int = 100,  # Reduced from 350 - converges faster with proper preprocessing
    batch_size: int = 32,
    learning_rate: float = 3e-4,  # Paper default
    weight_decay: float = 1e-4,
    dropout: float = 0.1,  # Lower dropout for transformer
    save_path: str = "weights/dagam_classifier.pth",
    use_amp: bool = True,
    num_workers: int = 4,
    early_stop_patience: int = 20,
    target_size: Tuple[int, int] = (224, 224)
) -> DaGAMTransPaper:
    """
    Train DaGAM-Trans Classifier (Production-Ready)

    Args:
        train_dir: Training data directory
        val_dir: Validation data directory
        model_size: Model size ("small", "base", "large")
        epochs: Number of epochs (100 is usually sufficient)
        batch_size: Batch size
        learning_rate: Learning rate (paper default: 3e-4)
        weight_decay: Weight decay for regularization
        dropout: Dropout rate
        save_path: Path to save model
        use_amp: Use mixed precision training
        num_workers: Data loader workers
        early_stop_patience: Early stopping patience
        target_size: Target image size

    Returns:
        Trained DaGAMTransPaper model
    """
    # Set random seeds
    random.seed(1337)
    np.random.seed(1337)
    torch.manual_seed(1337)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    # Create datasets with DaGAM preprocessing
    logger.info("Loading datasets with DaGAM preprocessing (inversion + CLAHE)...")
    train_dataset = SignatureClassificationDataset(
        train_dir, target_size, augment=True, is_training=True
    )
    val_dataset = SignatureClassificationDataset(
        val_dir, target_size, augment=False, is_training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")

    # Create model - use DaGAMTransPaper (the working implementation)
    logger.info(f"Creating DaGAMTransPaper (size={model_size})")
    model = DaGAMTransPaper(
        model_size=model_size,
        dropout=dropout
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {params:,}")

    # Loss function - CrossEntropyLoss
    criterion = nn.CrossEntropyLoss()

    # Optimizer - AdamW works well for transformers
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999)
    )

    # Learning rate scheduler - Cosine annealing (better than StepLR for transformers)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if use_amp and torch.cuda.is_available() else None

    # Training loop
    best_f1 = 0.0
    best_acc = 0.0
    patience_counter = 0

    logger.info("=" * 70)
    logger.info("Starting DaGAM-Trans Classifier Training")
    logger.info("=" * 70)

    for epoch in range(epochs):
        logger.info(f"\nEpoch {epoch + 1}/{epochs}")
        logger.info("-" * 50)

        epoch_start = time.time()

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        # Step scheduler
        scheduler.step()

        epoch_time = time.time() - epoch_start

        # Log metrics
        logger.info(f"Train: Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.2%}")
        logger.info(f"Val: Loss={val_metrics['loss']:.4f}, Acc={val_metrics['accuracy']:.2%}")
        logger.info(f"F1={val_metrics['f1']:.4f}, Prec={val_metrics['precision']:.4f}, Rec={val_metrics['recall']:.4f}")
        logger.info(f"Separation: {val_metrics['separation']:.4f} (genuine={val_metrics['genuine_prob']:.3f}, forged={val_metrics['forged_prob']:.3f})")
        logger.info(f"FAR={val_metrics['far']:.4f}, FRR={val_metrics['frr']:.4f}")
        logger.info(f"LR: {scheduler.get_last_lr()[0]:.2e} | Time: {epoch_time:.1f}s")

        # Check for low separation (model not learning)
        if epoch < 5 and val_metrics['separation'] < 0.1:
            logger.warning("⚠️ LOW SEPARATION - model may not be learning!")

        # Check improvement
        improved = val_metrics['f1'] > best_f1 + 0.001 or val_metrics['accuracy'] > best_acc + 0.001

        if improved:
            best_f1 = max(best_f1, val_metrics['f1'])
            best_acc = max(best_acc, val_metrics['accuracy'])
            patience_counter = 0

            # Save model
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'val_f1': val_metrics['f1'],
                'val_accuracy': val_metrics['accuracy'],
                'model_size': model_size,
                'architecture': 'DaGAMTransPaper'
            }, save_path)

            logger.info(f"✓ Saved (F1={best_f1:.4f}, Acc={best_acc:.2%})")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                logger.info(f"\nEarly stopping at epoch {epoch + 1}")
                break

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETED!")
    logger.info("=" * 70)
    logger.info(f"Best F1 Score: {best_f1:.4f}")
    logger.info(f"Best Accuracy: {best_acc:.2%}")
    logger.info(f"Model saved to: {save_path}")

    # Load best model
    if Path(save_path).exists() and best_f1 > 0:
        try:
            checkpoint = torch.load(save_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("Loaded best model from checkpoint")
        except Exception as e:
            logger.warning(f"Could not load checkpoint: {e}")

    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DaGAM-Trans Classifier for Signature Forgery Detection (Production-Ready)"
    )
    parser.add_argument(
        "--train-dir",
        default="data/signatures/train",
        help="Training data directory"
    )
    parser.add_argument(
        "--val-dir",
        default="data/signatures/val",
        help="Validation data directory"
    )
    parser.add_argument(
        "--test-dir",
        default=None,
        help="Test data directory (optional, for final evaluation)"
    )
    parser.add_argument(
        "--model-size",
        choices=["small", "base", "large"],
        default="base",
        help="Model size"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of epochs (100 usually sufficient with proper preprocessing)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate (paper default: 3e-4)"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout rate"
    )
    parser.add_argument(
        "--save-path",
        default="weights/dagam_classifier.pth",
        help="Model save path"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Data loader workers"
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision training"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print("DaGAM-Trans Single-Image Classifier Training (Production-Ready)")
    print("Paper: 'DaGAM-Trans: Dual graph attention module-based transformer")
    print("        for offline signature forgery detection'")
    print("=" * 70)
    print("\nKey Preprocessing (CRITICAL for learning):")
    print("  - Invert images: strokes WHITE on BLACK background")
    print("  - Apply CLAHE contrast enhancement")
    print("  - Normalize to [-1, 1] range")

    print("\nConfiguration:")
    print(f"  Model size: {args.model_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Dropout: {args.dropout}")
    print(f"  Train dir: {args.train_dir}")
    print(f"  Val dir: {args.val_dir}")
    print(f"  Test dir: {args.test_dir if args.test_dir else 'Not specified'}")
    print(f"  Save path: {args.save_path}")

    # Check data exists
    if not Path(args.train_dir).exists():
        logger.error(f"Training directory not found: {args.train_dir}")
        return 1

    # Device for test evaluation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    target_size = (224, 224)

    try:
        model = train_classifier(
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            model_size=args.model_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            dropout=args.dropout,
            save_path=args.save_path,
            use_amp=not args.no_amp,
            num_workers=args.num_workers,
            early_stop_patience=args.patience
        )

        # Evaluate on test set if provided
        test_metrics = None
        if args.test_dir and Path(args.test_dir).exists():
            test_metrics = evaluate_on_test(
                model=model,
                test_dir=args.test_dir,
                target_size=target_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device
            )
        elif args.test_dir:
            logger.warning(f"Test directory not found: {args.test_dir}")

        print("\n" + "=" * 70)
        print("✅ Training Completed Successfully!")
        print("=" * 70)
        print(f"\nModel saved to: {args.save_path}")

        if test_metrics:
            print(f"\nTest Set Performance:")
            print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"  F1 Score: {test_metrics['f1']:.4f}")
            print(f"  FAR: {test_metrics['far']:.4f}")
            print(f"  FRR: {test_metrics['frr']:.4f}")

        print("\nUsage:")
        print("  from inksure.models.classifier import DaGAMTransPaper, load_dagam_paper")
        print(f"  model = load_dagam_paper('{args.save_path}')")
        print("  # For serving, use SignaturePreprocessor with model_type='dagam'")

        return 0

    except Exception as e:
        logger.exception(f"Training failed: {e}")
        print("\n" + "=" * 70)
        print("❌ Training Failed")
        print("=" * 70)
        return 1


if __name__ == "__main__":
    sys.exit(main())

