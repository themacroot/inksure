#!/usr/bin/env python3
"""
DaGAM-Trans Single-Image Classifier Training Script

Trains the DaGAMClassifier using single-image classification as per the paper:
"DaGAM-Trans: Dual graph attention module-based transformer for
offline signature forgery detection"

Paper Approach:
- Input: Single signature image
- Output: {genuine=1, forged=0}
- Loss: Cross-entropy
- Method: Direct classification (NOT Siamese/pairwise)

Usage:
    python train_dagam_classifier.py --epochs 350 --batch-size 64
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

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import from new modular structure
from inksure.models.classifier import DaGAMClassifier
from inksure.core.preprocessing import SignaturePreprocessor
from inksure.config import Settings


class SignatureClassificationDataset(Dataset):
    """
    Dataset for DaGAM single-image classifier training (Paper's approach)

    Returns (image, label) tuples where:
    - label = 1: genuine signature
    - label = 0: forged signature

    This is the CORRECT approach per the DaGAM-Trans paper.
    """

    def __init__(
        self,
        data_dir: str,
        target_size: Tuple[int, int] = (224, 224),  # Standard transformer input
        augment: bool = True,
        use_dagam_preprocessing: bool = True  # Use DaGAM preprocessing by default for DaGAMClassifier
    ):
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.augment = augment

        # For DaGAM-Trans: DON'T use binarization - it destroys discriminative features!
        # The paper may have used different data or preprocessing.
        # For signature verification, we need to preserve stroke intensity variations.

        self.preprocessor = SignaturePreprocessor(
            model_type='graph',  # Use siamese preprocessing (no binarization)
            target_size=target_size,
            resize=True,
            binarize=False,  # CRITICAL: Don't binarize - preserves stroke intensity
            contrast_enhance=False,
            denoise=True,
            remove_borders=True
        )

        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Load individual signature images with labels"""
        # Structure: data_dir/person_XXX/genuine_*.png, forged_*.png
        persons = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])

        logger.info(f"Found {len(persons)} persons in dataset")

        genuine_count = 0
        forged_count = 0

        for person_dir in persons:
            # Load genuine signatures: label = 1
            genuine_sigs = list(person_dir.glob("genuine_*.png"))
            for sig_path in genuine_sigs:
                self.samples.append({
                    'path': sig_path,
                    'label': 1  # Genuine
                })
                genuine_count += 1

            # Load forged signatures: label = 0
            forged_sigs = list(person_dir.glob("forged_*.png"))
            for sig_path in forged_sigs:
                self.samples.append({
                    'path': sig_path,
                    'label': 0  # Forged
                })
                forged_count += 1

        logger.info(f"Found {genuine_count} genuine and {forged_count} forged signatures")

        # Balance the dataset (undersample majority class)
        genuine_samples = [s for s in self.samples if s['label'] == 1]
        forged_samples = [s for s in self.samples if s['label'] == 0]

        min_count = min(len(genuine_samples), len(forged_samples))
        if min_count > 0:
            random.shuffle(genuine_samples)
            random.shuffle(forged_samples)
            self.samples = genuine_samples[:min_count] + forged_samples[:min_count]
            random.shuffle(self.samples)

        logger.info(f"Balanced dataset: {len(self.samples)} total samples ({min_count} per class)")

    def __len__(self):
        return len(self.samples)

    def _apply_augmentation(self, img: np.ndarray) -> np.ndarray:
        """
        Apply augmentation as per DaGAM-Trans paper:
        - Random rotation (±15°)
        - Random translation (±10%)
        - Random scaling (0.9-1.1)
        - Random horizontal flip (low probability for signatures)
        """
        import cv2

        h, w = img.shape[:2]

        # Random rotation (±15 degrees)
        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # Random translation (±10% of image size)
        if random.random() < 0.5:
            tx = random.uniform(-0.1, 0.1) * w
            ty = random.uniform(-0.1, 0.1) * h
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # Random scaling (0.9-1.1)
        if random.random() < 0.5:
            scale = random.uniform(0.9, 1.1)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            # Pad or crop back to original size
            if scale > 1:
                # Crop center
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                img = img[start_h:start_h+h, start_w:start_w+w]
            else:
                # Pad to original size
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                img = cv2.copyMakeBorder(img, pad_h, h-new_h-pad_h, pad_w, w-new_w-pad_w,
                                        cv2.BORDER_REPLICATE)

        # Ensure correct size
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))

        return img

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        img_pil = Image.open(str(sample['path']))
        img_np = np.array(img_pil)

        # Apply augmentation during training
        if self.augment:
            img_np = self._apply_augmentation(img_np)

        # Preprocess
        img_processed = self.preprocessor.preprocess(img_np)

        # Convert to tensor
        img_tensor = torch.from_numpy(img_processed).float().unsqueeze(0)
        label = torch.tensor(sample['label'], dtype=torch.long)  # CrossEntropyLoss expects long

        return img_tensor, label


def train_epoch(
    model: DaGAMClassifier,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = True
) -> Dict[str, float]:
    """Train for one epoch with single-image inputs"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        # Verify tensor shapes on first batch
        if batch_idx == 0:
            logger.info(f"  First batch shapes: images={images.shape}, labels={labels.shape}")
            logger.info(f"  Value range: images=[{images.min():.3f}, {images.max():.3f}]")
            logger.info(f"  Labels distribution: {labels.unique(return_counts=True)}")

        images = images.to(device)
        labels = labels.long().to(device)  # CrossEntropyLoss expects long labels

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)  # Single image input!
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            # Gradient clipping to prevent explosion
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)  # Single image input!
            loss = criterion(logits, labels)
            loss.backward()
            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                f"  Batch [{batch_idx + 1}/{len(train_loader)}] | "
                f"Loss: {loss.item():.4f} | Acc: {correct/total:.2%}"
            )
            # Debug: Log sample logits and labels to verify model is learning
            if (batch_idx + 1) % 50 == 0:
                with torch.no_grad():
                    probs = torch.softmax(logits, dim=1)
                    logger.debug(f"    Logits sample: {logits[0].cpu().tolist()}")
                    logger.debug(f"    Probs sample: {probs[0].cpu().tolist()}")
                    logger.debug(f"    Labels sample: {labels[:min(5, len(labels))].cpu().tolist()}")

                    # Monitor logit magnitudes
                    logit_range = logits.abs().max().item()
                    logit_std = logits.std().item()
                    logger.debug(f"    📈 Logit range: {logit_range:.3f}, std: {logit_std:.3f}")

    return {
        'loss': total_loss / len(train_loader),
        'accuracy': correct / total
    }


def validate(
    model: DaGAMClassifier,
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

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.long().to(device)

            logits = model(images)  # Single image input!
            loss = criterion(logits, labels)

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # True positives, false positives, etc.
    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    tn = ((all_preds == 0) & (all_labels == 0)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # False Acceptance Rate (FAR) and False Rejection Rate (FRR)
    far = fp / (fp + tn) if (fp + tn) > 0 else 0  # Forged accepted as genuine
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0  # Genuine rejected as forged

    return {
        'loss': total_loss / len(val_loader),
        'accuracy': correct / total,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'far': far,
        'frr': frr
    }


def evaluate_on_test(
    model: DaGAMClassifier,
    test_dir: str,
    target_size: Tuple[int, int],
    batch_size: int,
    num_workers: int,
    device: torch.device
) -> Dict[str, float]:
    """
    Evaluate model on test set

    Args:
        model: Trained DaGAMClassifier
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

    # Create test dataset
    test_dataset = SignatureClassificationDataset(
        test_dir, target_size, augment=False, use_dagam_preprocessing=True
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
    epochs: int = 350,  # Paper default
    batch_size: int = 32,  # Reduced for transformer model
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    save_path: str = "weights/dagam_classifier.pth",
    use_amp: bool = True,
    num_workers: int = 4,
    early_stop_patience: int = 50,  # Increased for 350-epoch training
    target_size: Tuple[int, int] = (224, 224)  # Standard transformer input size
) -> DaGAMClassifier:
    """
    Train DaGAM Classifier

    Args:
        train_dir: Training data directory
        val_dir: Validation data directory
        model_size: Model size ("small", "base", "large")
        epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        weight_decay: Weight decay for regularization
        dropout: Dropout rate
        save_path: Path to save model
        use_amp: Use mixed precision training
        num_workers: Data loader workers
        early_stop_patience: Early stopping patience
        target_size: Target image size

    Returns:
        Trained DaGAMClassifier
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

    # Create datasets
    logger.info("Loading datasets...")
    # DaGAM-Trans paper requires graph preprocessing with proper resizing
    # Augmentation is applied during training only
    train_dataset = SignatureClassificationDataset(
        train_dir, target_size, augment=True, use_dagam_preprocessing=True
    )
    val_dataset = SignatureClassificationDataset(
        val_dir, target_size, augment=False, use_dagam_preprocessing=True  # No augmentation for validation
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

    # Create model
    logger.info(f"Creating DaGAMClassifier (size={model_size})")
    model = DaGAMClassifier(
        model_size=model_size,
        dropout=dropout
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {params:,}")

    # Loss function - CrossEntropyLoss with label smoothing
    # Label smoothing helps prevent overconfident predictions and improves generalization
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Optimizer - AdamW works well for transformers
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999)  # Standard transformer betas
    )

    # Learning rate scheduler - Paper uses decay every 5 epochs
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,  # Decay every 5 epochs as per paper
        gamma=0.9     # Decay factor
    )

    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if use_amp and torch.cuda.is_available() else None

    # Training loop
    best_val_loss = float('inf')
    best_f1 = 0.0
    patience_counter = 0

    logger.info("=" * 70)
    logger.info("Starting DaGAM Classifier Training")
    logger.info("=" * 70)

    for epoch in range(epochs):
        logger.info(f"\nEpoch {epoch + 1}/{epochs}")
        logger.info("-" * 50)

        epoch_start = time.time()

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, scheduler, scaler, use_amp
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        # Step scheduler after validation (every epoch)
        if scheduler is not None:
            scheduler.step()


        epoch_time = time.time() - epoch_start

        # Log metrics with emphasis on FAR/FRR (paper's key metrics)
        logger.info(f"\nEpoch {epoch + 1} Summary:")
        logger.info(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2%}")
        logger.info(f"  Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.2%}")
        logger.info(f"  F1 Score: {val_metrics['f1']:.4f} | Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f}")
        # FAR/FRR are the key metrics in signature verification (paper focus)
        logger.info(f"  🎯 FAR: {val_metrics['far']:.4f} (False Accept) | FRR: {val_metrics['frr']:.4f} (False Reject)")
        eer_approx = (val_metrics['far'] + val_metrics['frr']) / 2
        logger.info(f"  📊 EER (approx): {eer_approx:.4f} | LR: {scheduler.get_last_lr()[0]:.2e} | Time: {epoch_time:.1f}s")

        # =====================================================================
        # EMBEDDING QUALITY MONITORING (detect embedding collapse)
        # =====================================================================
        if (epoch + 1) % 10 == 0 or epoch < 5:  # Log frequently early, then every 10 epochs
            model.eval()
            with torch.no_grad():
                # Get a small sample batch for analysis (single-image format)
                sample_batch = next(iter(val_loader))
                images, labels = sample_batch
                images = images[:16].to(device)  # Sample of 16 images
                labels = labels[:16].to(device)

                # Extract embeddings
                embeddings = model.encoder(images)

                # Compute statistics
                emb_mean, emb_std = embeddings.mean().item(), embeddings.std().item()
                emb_min, emb_max = embeddings.min().item(), embeddings.max().item()

                # Separate genuine and forged embeddings
                genuine_mask = labels == 1
                forged_mask = labels == 0

                if genuine_mask.any():
                    genuine_emb = embeddings[genuine_mask]
                    genuine_std = genuine_emb.std().item()
                    genuine_mean = genuine_emb.mean().item()
                else:
                    genuine_std = genuine_mean = 0.0

                if forged_mask.any():
                    forged_emb = embeddings[forged_mask]
                    forged_std = forged_emb.std().item()
                    forged_mean = forged_emb.mean().item()
                else:
                    forged_std = forged_mean = 0.0

                # Inter-class separation (key metric for classification)
                if genuine_mask.any() and forged_mask.any():
                    inter_class_dist = torch.norm(genuine_emb.mean(0) - forged_emb.mean(0), p=2).item()
                else:
                    inter_class_dist = 0.0

                logger.info(f"  🧠 Embeddings: overall_std={emb_std:.4f}, range=[{emb_min:.3f}, {emb_max:.3f}]")
                logger.info(f"  🧠 Genuine: mean={genuine_mean:.4f}, std={genuine_std:.4f}")
                logger.info(f"  🧠 Forged: mean={forged_mean:.4f}, std={forged_std:.4f}")
                logger.info(f"  🧠 Inter-class distance: {inter_class_dist:.4f}")

                # WARNING: Detect embedding collapse
                if emb_std < 0.1:
                    logger.warning(f"  ⚠️  EMBEDDING COLLAPSE DETECTED! overall_std < 0.1")
                if inter_class_dist < 0.5:
                    logger.warning(f"  ⚠️  POOR CLASS SEPARATION! inter_class_dist < 0.5")

            model.train()  # Return to training mode

        # Save best model (by F1 score for balanced metric)
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_val_loss = val_metrics['loss']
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
                'architecture_version': 'dagam_v2_gcn_gat'  # Version marker for compatibility
            }, save_path)

            logger.info(f"  ✓ NEW BEST MODEL! F1: {best_f1:.4f}")
        else:
            patience_counter += 1
            logger.info(f"  No improvement ({patience_counter}/{early_stop_patience})")

        # Early stopping
        if patience_counter >= early_stop_patience:
            logger.info(f"\nEarly stopping at epoch {epoch + 1}")
            break

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETED!")
    logger.info("=" * 70)
    logger.info(f"Best F1 Score: {best_f1:.4f}")
    logger.info(f"Model saved to: {save_path}")

    # Load best model if it was saved during this training run
    if Path(save_path).exists() and best_f1 > 0:
        try:
            checkpoint = torch.load(save_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("Loaded best model from checkpoint")
        except RuntimeError as e:
            logger.warning(f"Could not load checkpoint (architecture mismatch?): {e}")
            logger.info("Using model from final training epoch instead")
    else:
        logger.warning("No checkpoint saved (no improvement during training)")

    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DaGAM-Trans Classifier for Signature Forgery Detection"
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
        default=350,  # Paper uses 350 epochs for optimal results
        help="Number of epochs (paper uses 350)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,  # Reduced from 64 to handle larger transformer model
        help="Batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,  # Paper uses 1e-3; 1e-4 is too low for training from scratch
        help="Learning rate"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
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
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print("DaGAM-Trans Single-Image Classifier Training")
    print("Paper: 'DaGAM-Trans: Dual graph attention module-based transformer")
    print("        for offline signature forgery detection'")
    print("Training Approach: Single-image classification (paper's method)")
    print("=" * 70)

    print("\nConfiguration:")
    print(f"  Model size: {args.model_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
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
            num_workers=args.num_workers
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
        print("  from inksure.core import load_dagam_classifier")
        print(f"  classifier = load_dagam_classifier('{args.save_path}')")
        print("  is_genuine, confidence = classifier.verify(test_sig, [ref1, ref2])")

        return 0

    except Exception as e:
        logger.exception(f"Training failed: {e}")
        print("\n" + "=" * 70)
        print("❌ Training Failed")
        print("=" * 70)
        return 1


if __name__ == "__main__":
    sys.exit(main())

