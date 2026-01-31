#!/usr/bin/env python3
"""
Simple Vision Transformer for Signature Classification

A minimal, working baseline that removes the complex DaGAM components
while still using the transformer architecture for signature classification.

This demonstrates that:
1. The data preprocessing is correct
2. The task is learnable
3. The issue is with the DaGAM architecture complexity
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


class SignatureDataset(Dataset):
    """Dataset for signature classification with proper preprocessing."""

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
        """Proper preprocessing for signature verification."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Crop to content
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)

        if coords is not None and len(coords) > 0:
            x, y, w, h = cv2.boundingRect(coords)
            pad = 15
            x, y = max(0, x - pad), max(0, y - pad)
            w = min(image.shape[1] - x, w + 2 * pad)
            h = min(image.shape[0] - y, h + 2 * pad)
            image = image[y:y+h, x:x+w]

        # INVERT: strokes become white on black
        image = 255 - image

        # CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = clahe.apply(image)

        # Resize maintaining aspect ratio
        th, tw = self.target_size
        oh, ow = image.shape
        scale = min(tw / ow, th / oh) * 0.85
        nw, nh = max(1, int(ow * scale)), max(1, int(oh * scale))

        resized = cv2.resize(image, (nw, nh),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

        # Center on BLACK canvas
        canvas = np.zeros((th, tw), dtype=np.uint8)
        yo, xo = (th - nh) // 2, (tw - nw) // 2
        canvas[yo:yo+nh, xo:xo+nw] = resized

        # Normalize to [-1, 1]
        image_float = canvas.astype(np.float32) / 255.0
        image_float = (image_float - 0.5) / 0.5

        return image_float

    def augment_image(self, image: np.ndarray) -> np.ndarray:
        if not self.augment:
            return image

        if random.random() < 0.3:
            angle = random.uniform(-8, 8)
            h, w = image.shape
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h),
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)

        if random.random() < 0.4:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-0.15, 0.15)
            image = np.clip(alpha * image + beta, -1, 1)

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


class SimpleViT(nn.Module):
    """
    Simple Vision Transformer for signature classification.
    Stripped-down version without complex graph operations.
    """

    def __init__(self, dim=256, depth=4, heads=4, patch_size=16, dropout=0.1):
        super().__init__()

        self.patch_size = patch_size

        # Patch embedding
        self.patch_embed = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)
        self.patch_norm = nn.LayerNorm(dim)

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Positional embedding (learnable)
        num_patches = (224 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer blocks (standard, no graph ops)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, heads, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)

        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        B = x.size(0)

        # Patch embedding
        x = self.patch_embed(x)  # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        x = self.patch_norm(x)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Add positional embedding
        x = x + self.pos_embed

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        # Classification from CLS token
        x = self.norm(x[:, 0])
        return self.head(x)


class TransformerBlock(nn.Module):
    """Standard transformer block with multi-head self-attention."""

    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # Self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out

        # MLP
        x = x + self.mlp(self.norm2(x))
        return x


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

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
    parser = argparse.ArgumentParser(description='Train Simple ViT for Signature Classification')
    parser.add_argument('--train-dir', default='data/signatures/train')
    parser.add_argument('--val-dir', default='data/signatures/val')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save-path', default='weights/simple_vit.pth')
    parser.add_argument('--patience', type=int, default=15)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Simple ViT Training for Signature Classification")
    logger.info("=" * 60)
    logger.info(f"Learning rate: {args.lr}")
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

    # Model
    model = SimpleViT(dim=256, depth=4, heads=4, dropout=0.1).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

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

        improved = val_metrics['f1'] > best_f1 + 0.001 or val_metrics['accuracy'] > best_acc + 0.001

        if improved:
            best_f1 = max(best_f1, val_metrics['f1'])
            best_acc = max(best_acc, val_metrics['accuracy'])
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
            }, args.save_path)
            logger.info(f"✓ Saved (F1={best_f1:.4f}, Acc={best_acc:.2%})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        if epoch <= 5 and val_metrics['separation'] < 0.1:
            logger.warning("⚠️ LOW SEPARATION - model may not be learning!")

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"Best F1: {best_f1:.4f}")
    logger.info(f"Best Accuracy: {best_acc:.2%}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

