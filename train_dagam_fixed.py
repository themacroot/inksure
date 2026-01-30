#!/usr/bin/env python3
"""
FIXED DaGAM-Trans Classifier Training Script

Key fixes:
1. DISABLE binarization - it destroys discriminative features
2. Use simpler preprocessing that preserves stroke intensity
3. Add warmup learning rate schedule
4. Use label smoothing for better generalization
5. Increase learning rate initially

Based on analysis of training failure:
- Loss stuck at 0.693 = model outputting 50/50
- Inter-class distance = 0 = no feature separation
- Binarization makes genuine and forged look identical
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

sys.path.insert(0, str(Path(__file__).parent))

from inksure.models.classifier import DaGAMClassifier
from inksure.config import Settings


class FixedSignatureDataset(Dataset):
    """
    Fixed dataset that preserves discriminative features.

    Key changes from original:
    - NO binarization (keeps stroke intensity/pressure info)
    - Simple preprocessing that preserves features
    - Proper augmentation for training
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

        if is_training:
            random.shuffle(self.samples)

    def _load_samples(self):
        """Load signature images with labels"""
        persons = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        logger.info(f"Found {len(persons)} persons in dataset")

        genuine_count = 0
        forged_count = 0

        for person_dir in persons:
            # Genuine signatures: label = 1
            for sig_path in person_dir.glob("genuine_*.png"):
                self.samples.append({
                    'path': str(sig_path),
                    'label': 1,
                    'person': person_dir.name
                })
                genuine_count += 1

            # Forged signatures: label = 0
            for sig_path in person_dir.glob("forged_*.png"):
                self.samples.append({
                    'path': str(sig_path),
                    'label': 0,
                    'person': person_dir.name
                })
                forged_count += 1

        logger.info(f"Loaded {genuine_count} genuine, {forged_count} forged signatures")
        logger.info(f"Total samples: {len(self.samples)}")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Simple preprocessing that PRESERVES discriminative features.

        NO binarization - keep stroke intensity information!
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Light denoising (preserves edges)
        image = cv2.bilateralFilter(image, 5, 50, 50)

        # Find signature region and crop with padding
        _, binary_mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary_mask)

        if coords is not None and len(coords) > 0:
            x, y, w, h = cv2.boundingRect(coords)
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)
            image = image[y:y+h, x:x+w]

        # Resize maintaining aspect ratio
        h, w = image.shape
        target_h, target_w = self.target_size

        scale = min(target_w / w, target_h / h) * 0.9  # 90% to leave margin
        new_w = int(w * scale)
        new_h = int(h * scale)

        if scale < 1:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Center on white canvas
        canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        # Normalize to [0, 1]
        image = canvas.astype(np.float32) / 255.0

        return image

    def augment_image(self, image: np.ndarray) -> np.ndarray:
        """Apply augmentation for training"""
        if not self.augment:
            return image

        # Random small rotation (-5 to 5 degrees)
        if random.random() < 0.3:
            angle = random.uniform(-5, 5)
            h, w = image.shape
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h),
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=1.0)

        # Random horizontal flip (rare for signatures)
        if random.random() < 0.05:
            image = np.fliplr(image)

        # Random brightness/contrast adjustment
        if random.random() < 0.3:
            alpha = random.uniform(0.9, 1.1)  # Contrast
            beta = random.uniform(-0.05, 0.05)  # Brightness
            image = np.clip(alpha * image + beta, 0, 1)

        # Random noise
        if random.random() < 0.2:
            noise = np.random.normal(0, 0.02, image.shape)
            image = np.clip(image + noise, 0, 1)

        return image.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        image = cv2.imread(sample['path'], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image: {sample['path']}")

        # Preprocess (NO binarization!)
        image = self.preprocess(image)

        # Augment if training
        if self.is_training:
            image = self.augment_image(image)

        # Convert to tensor [1, H, W]
        tensor = torch.from_numpy(image).float().unsqueeze(0)
        label = torch.tensor(sample['label'], dtype=torch.long)

        return tensor, label


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, total_epochs):
    """Train one epoch with detailed logging"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        logits = model(images)
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Stats
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        # Log first batch details
        if batch_idx == 0:
            with torch.no_grad():
                probs = F.softmax(logits, dim=1)
                logger.info(f"  First batch: logits_std={logits.std():.4f}, "
                           f"probs_range=[{probs.min():.3f}, {probs.max():.3f}]")

        if (batch_idx + 1) % 10 == 0:
            logger.info(f"  Batch [{batch_idx+1}/{len(train_loader)}] "
                       f"Loss: {loss.item():.4f} Acc: {correct/total:.2%}")

    return {
        'loss': total_loss / len(train_loader),
        'accuracy': correct / total
    }


def validate(model, val_loader, criterion, device):
    """Validate model"""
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
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Metrics
    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    tn = ((all_preds == 0) & (all_labels == 0)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0

    # Check probability distribution
    genuine_probs = all_probs[all_labels == 1]
    forged_probs = all_probs[all_labels == 0]

    prob_separation = abs(genuine_probs.mean() - forged_probs.mean()) if len(genuine_probs) > 0 and len(forged_probs) > 0 else 0

    return {
        'loss': total_loss / len(val_loader),
        'accuracy': correct / total,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'far': far,
        'frr': frr,
        'prob_separation': prob_separation,
        'genuine_prob_mean': genuine_probs.mean() if len(genuine_probs) > 0 else 0,
        'forged_prob_mean': forged_probs.mean() if len(forged_probs) > 0 else 0
    }


def main():
    parser = argparse.ArgumentParser(description='Train DaGAM Classifier (FIXED)')
    parser.add_argument('--train-dir', default='data/signatures/train')
    parser.add_argument('--val-dir', default='data/signatures/val')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)  # Higher LR
    parser.add_argument('--model-size', default='small', choices=['small', 'base', 'large'])
    parser.add_argument('--save-path', default='weights/dagam_classifier_fixed.pth')
    parser.add_argument('--patience', type=int, default=20)

    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("FIXED DaGAM Classifier Training")
    logger.info("=" * 70)
    logger.info(f"Key fixes applied:")
    logger.info(f"  - NO binarization (preserves stroke intensity)")
    logger.info(f"  - Higher learning rate: {args.lr}")
    logger.info(f"  - Simpler model: {args.model_size}")
    logger.info(f"  - Label smoothing for better generalization")
    logger.info("=" * 70)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Datasets (NO binarization!)
    train_dataset = FixedSignatureDataset(
        args.train_dir,
        target_size=(224, 224),
        augment=True,
        is_training=True
    )

    val_dataset = FixedSignatureDataset(
        args.val_dir,
        target_size=(224, 224),
        augment=False,
        is_training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Model - use SMALLER model for this task
    model = DaGAMClassifier(
        model_size=args.model_size,
        dropout=0.5  # Higher dropout to prevent overfitting
    ).to(device)

    logger.info(f"Model: DaGAMClassifier ({args.model_size})")
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total parameters: {total_params:,}")

    # Loss with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Optimizer with higher LR
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01
    )

    # Cosine annealing scheduler with warmup
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2
    )

    # Training
    best_f1 = 0
    best_acc = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")
        logger.info("-" * 50)

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        # Update scheduler
        scheduler.step()

        # Log metrics
        logger.info(f"Train Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['accuracy']:.2%}")
        logger.info(f"Val Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.2%}")
        logger.info(f"F1: {val_metrics['f1']:.4f} | Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f}")
        logger.info(f"FAR: {val_metrics['far']:.4f} | FRR: {val_metrics['frr']:.4f}")
        logger.info(f"Prob separation: {val_metrics['prob_separation']:.4f} "
                   f"(genuine={val_metrics['genuine_prob_mean']:.3f}, forged={val_metrics['forged_prob_mean']:.3f})")
        logger.info(f"LR: {optimizer.param_groups[0]['lr']:.2e}")

        # Check for improvement
        improved = False
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            improved = True
        if val_metrics['accuracy'] > best_acc:
            best_acc = val_metrics['accuracy']
            improved = True

        if improved:
            patience_counter = 0
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
                'model_size': args.model_size
            }, args.save_path)
            logger.info(f"✓ Saved best model (F1={best_f1:.4f}, Acc={best_acc:.2%})")
        else:
            patience_counter += 1
            logger.info(f"No improvement ({patience_counter}/{args.patience})")

            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Diagnostic: Check if model is learning
        if epoch <= 5 and val_metrics['prob_separation'] < 0.1:
            logger.warning("⚠️ LOW PROBABILITY SEPARATION - model may not be learning!")
            logger.warning("   Check: preprocessing, learning rate, model complexity")

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info(f"Best F1: {best_f1:.4f}")
    logger.info(f"Best Accuracy: {best_acc:.2%}")
    logger.info(f"Model saved to: {args.save_path}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

