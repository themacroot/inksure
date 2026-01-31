#!/usr/bin/env python3
"""
Train DaGAM-Trans (Paper-faithful Implementation)

This uses the cleaner, simpler implementation that closely follows the paper.
Key differences from the complex version:
- Simpler graph operations
- CLS token separated during DaGAM blocks
- No GMSAPool (uses CLS directly)
- Paper's default hyperparameters

Usage:
    python train_dagam_paper.py --epochs 100 --batch-size 32
    python train_dagam_paper.py --model-size small --epochs 50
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
from typing import Tuple
from loguru import logger
import random
import cv2

sys.path.insert(0, str(Path(__file__).parent))

from inksure.models.classifier import DaGAMTransPaper


class SignatureDataset(Dataset):
    """Dataset for signature classification (no binarization)."""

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
        self.samples = []
        self._load_samples()
        if is_training:
            random.shuffle(self.samples)

    def _load_samples(self):
        persons = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        genuine_count = forged_count = 0

        for person_dir in persons:
            for sig_path in person_dir.glob("genuine_*.png"):
                self.samples.append({'path': str(sig_path), 'label': 1})
                genuine_count += 1
            for sig_path in person_dir.glob("forged_*.png"):
                self.samples.append({'path': str(sig_path), 'label': 0})
                forged_count += 1

        logger.info(f"Loaded {genuine_count} genuine, {forged_count} forged from {len(persons)} persons")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocessing for signature verification.

        Key changes for proper learning:
        1. INVERT image so strokes are high values (white) on black background
        2. Apply contrast enhancement to make strokes more visible
        3. Proper normalization for neural network input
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
        # This is standard for signature recognition - strokes should be the signal
        image = 255 - image

        # Apply CLAHE for contrast enhancement (helps with faint strokes)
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

        # Convert to float and normalize to [0, 1]
        image_float = canvas.astype(np.float32) / 255.0

        # ImageNet-style normalization (mean=0.5, std=0.5 for grayscale)
        # This centers the data around 0 which helps gradient flow
        image_float = (image_float - 0.5) / 0.5  # Now in range [-1, 1]

        return image_float

    def augment_image(self, image: np.ndarray) -> np.ndarray:
        """Augmentation for normalized images in [-1, 1] range."""
        if not self.augment:
            return image

        # Random rotation
        if random.random() < 0.3:
            angle = random.uniform(-8, 8)
            h, w = image.shape
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            # Border value is -1 (black in [-1,1] space)
            image = cv2.warpAffine(image, M, (w, h),
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)

        # Random brightness/contrast (adjusted for [-1,1] range)
        if random.random() < 0.4:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-0.15, 0.15)
            image = np.clip(alpha * image + beta, -1, 1)

        # Random noise
        if random.random() < 0.2:
            noise = np.random.normal(0, 0.05, image.shape)
            image = np.clip(image + noise, -1, 1)

        return image.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = cv2.imread(sample['path'], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load: {sample['path']}")

        image = self.preprocess(image)
        image = self.augment_image(image)

        tensor = torch.from_numpy(image).float().unsqueeze(0)
        label = torch.tensor(sample['label'], dtype=torch.long)
        return tensor, label


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 20 == 0:
            logger.info(f"  Batch [{batch_idx+1}/{len(loader)}] "
                       f"Loss: {loss.item():.4f} Acc: {correct/total:.2%}")

    return {'loss': total_loss / len(loader), 'accuracy': correct / total}


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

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

    # Probability separation
    genuine_probs = all_probs[all_labels == 1]
    forged_probs = all_probs[all_labels == 0]
    separation = abs(genuine_probs.mean() - forged_probs.mean()) if len(genuine_probs) > 0 and len(forged_probs) > 0 else 0

    return {
        'loss': total_loss / len(loader),
        'accuracy': correct / total,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'separation': separation,
        'genuine_prob': genuine_probs.mean() if len(genuine_probs) > 0 else 0,
        'forged_prob': forged_probs.mean() if len(forged_probs) > 0 else 0
    }


def main():
    parser = argparse.ArgumentParser(description='Train DaGAM-Trans (Paper)')
    parser.add_argument('--train-dir', default='data/signatures/train')
    parser.add_argument('--val-dir', default='data/signatures/val')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)  # Paper default
    parser.add_argument('--model-size', default='base', choices=['small', 'base', 'large'])
    parser.add_argument('--save-path', default='weights/dagam_paper.pth')
    parser.add_argument('--patience', type=int, default=20)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("DaGAM-Trans Training (Paper-faithful Implementation)")
    logger.info("=" * 60)
    logger.info(f"Model size: {args.model_size}")
    logger.info(f"Learning rate: {args.lr} (paper default: 3e-4)")
    logger.info(f"Epochs: {args.epochs}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Data
    train_data = SignatureDataset(args.train_dir, augment=True, is_training=True)
    val_data = SignatureDataset(args.val_dir, augment=False, is_training=False)

    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    # Model (paper-faithful)
    model = DaGAMTransPaper(model_size=args.model_size, dropout=0.1).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training components (paper defaults)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_f1, best_acc = 0, 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")
        logger.info("-" * 40)

        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        logger.info(f"Train: Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.2%}")
        logger.info(f"Val: Loss={val_metrics['loss']:.4f}, Acc={val_metrics['accuracy']:.2%}")
        logger.info(f"F1={val_metrics['f1']:.4f}, Prec={val_metrics['precision']:.4f}, Rec={val_metrics['recall']:.4f}")
        logger.info(f"Separation: {val_metrics['separation']:.4f} "
                   f"(genuine={val_metrics['genuine_prob']:.3f}, forged={val_metrics['forged_prob']:.3f})")
        logger.info(f"LR: {scheduler.get_last_lr()[0]:.2e}")

        # Check improvement
        improved = val_metrics['f1'] > best_f1 + 0.001 or val_metrics['accuracy'] > best_acc + 0.001

        if improved:
            best_f1 = max(best_f1, val_metrics['f1'])
            best_acc = max(best_acc, val_metrics['accuracy'])
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
                'model_size': args.model_size,
                'architecture': 'DaGAMTransPaper'
            }, args.save_path)
            logger.info(f"✓ Saved (F1={best_f1:.4f}, Acc={best_acc:.2%})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Warning if model isn't learning
        if epoch <= 5 and val_metrics['separation'] < 0.1:
            logger.warning("⚠️ LOW SEPARATION - model may not be learning!")

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"Best F1: {best_f1:.4f}")
    logger.info(f"Best Accuracy: {best_acc:.2%}")
    logger.info(f"Model saved to: {args.save_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

