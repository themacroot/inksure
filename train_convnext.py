#!/usr/bin/env python3
"""
ConvNeXt Siamese Network Training for Signature Verification

This script trains the ConvNeXt-based Siamese Network for signature verification.
ConvNeXt is a modernized CNN that combines:
- Large 7×7 kernels for better receptive fields
- Inverted bottleneck design
- Layer Normalization
- GELU activation

Usage:
    python train_convnext.py --train-dir data/signatures/train --val-dir data/signatures/val
    python train_convnext.py --model-size signature --epochs 100
    python train_convnext.py --model-size tiny --lr 1e-4 --batch-size 16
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
from typing import Tuple, Optional
from loguru import logger
import random
import cv2
import time

sys.path.insert(0, str(Path(__file__).parent))

from inksure.core.convnext_encoder import SiameseNetworkConvNeXt


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese Networks

    For genuine pairs (label=1): minimize distance
    For forged pairs (label=0): maximize distance up to margin
    """
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, distance: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        # label: 1 for similar (genuine), 0 for dissimilar (forged)
        loss_similar = label * torch.pow(distance, 2)
        loss_dissimilar = (1 - label) * torch.pow(
            torch.clamp(self.margin - distance, min=0.0), 2
        )
        return (loss_similar + loss_dissimilar).mean()


class SignaturePairDataset(Dataset):
    """
    Dataset for signature pair training (Siamese approach)

    Generates pairs of signatures:
    - Genuine pairs: two genuine signatures from same person
    - Forged pairs: genuine signature vs forged signature
    """

    def __init__(
        self,
        data_dir: str,
        target_size: Tuple[int, int] = (224, 224),
        augment: bool = True,
        is_training: bool = True,
        pairs_per_epoch: int = 5000
    ):
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.augment = augment and is_training
        self.is_training = is_training
        self.pairs_per_epoch = pairs_per_epoch

        # Organize by person
        self.persons = {}
        self._load_samples()

        # Generate pairs
        self.pairs = []
        self._generate_pairs()

    def _load_samples(self):
        """Load samples organized by person"""
        persons = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        total_genuine = total_forged = 0

        for person_dir in persons:
            person_id = person_dir.name
            self.persons[person_id] = {'genuine': [], 'forged': []}

            for sig_path in person_dir.glob("genuine_*.png"):
                self.persons[person_id]['genuine'].append(str(sig_path))
                total_genuine += 1

            for sig_path in person_dir.glob("forged_*.png"):
                self.persons[person_id]['forged'].append(str(sig_path))
                total_forged += 1

        # Remove persons without enough samples
        valid_persons = {
            pid: data for pid, data in self.persons.items()
            if len(data['genuine']) >= 2 or len(data['forged']) >= 1
        }
        self.persons = valid_persons

        logger.info(f"Loaded {total_genuine} genuine, {total_forged} forged from {len(self.persons)} persons")

    def _generate_pairs(self):
        """Generate signature pairs for training"""
        self.pairs = []
        person_ids = list(self.persons.keys())

        for _ in range(self.pairs_per_epoch):
            person_id = random.choice(person_ids)
            person_data = self.persons[person_id]

            # Decide pair type (50% genuine pairs, 50% forged pairs)
            if random.random() < 0.5 and len(person_data['genuine']) >= 2:
                # Genuine pair (same person, both genuine)
                sigs = random.sample(person_data['genuine'], 2)
                self.pairs.append((sigs[0], sigs[1], 1))  # label=1 for similar
            elif person_data['genuine'] and person_data['forged']:
                # Forged pair (genuine vs forged from same person)
                genuine_sig = random.choice(person_data['genuine'])
                forged_sig = random.choice(person_data['forged'])
                self.pairs.append((genuine_sig, forged_sig, 0))  # label=0 for dissimilar
            elif len(person_data['genuine']) >= 2:
                # Fallback to genuine pair
                sigs = random.sample(person_data['genuine'], 2)
                self.pairs.append((sigs[0], sigs[1], 1))

        if self.is_training:
            random.shuffle(self.pairs)

        logger.info(f"Generated {len(self.pairs)} pairs")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Proper preprocessing for signature verification"""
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
        """Apply data augmentation"""
        if not self.augment:
            return image

        # Random rotation
        if random.random() < 0.3:
            angle = random.uniform(-8, 8)
            h, w = image.shape
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h),
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)

        # Random contrast/brightness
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
        return len(self.pairs)

    def __getitem__(self, idx):
        path1, path2, label = self.pairs[idx]

        # Load images
        img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)

        if img1 is None:
            raise ValueError(f"Could not load: {path1}")
        if img2 is None:
            raise ValueError(f"Could not load: {path2}")

        # Preprocess
        img1 = self.preprocess(img1)
        img2 = self.preprocess(img2)

        # Augment
        img1 = self.augment_image(img1)
        img2 = self.augment_image(img2)

        # Convert to tensors
        tensor1 = torch.from_numpy(img1).float().unsqueeze(0)
        tensor2 = torch.from_numpy(img2).float().unsqueeze(0)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return tensor1, tensor2, label_tensor


class SignatureClassificationDataset(Dataset):
    """
    Dataset for simple classification (genuine vs forged)
    Alternative approach for training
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
        """Same preprocessing as pair dataset"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)

        if coords is not None and len(coords) > 0:
            x, y, w, h = cv2.boundingRect(coords)
            pad = 15
            x, y = max(0, x - pad), max(0, y - pad)
            w = min(image.shape[1] - x, w + 2 * pad)
            h = min(image.shape[0] - y, h + 2 * pad)
            image = image[y:y+h, x:x+w]

        image = 255 - image
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = clahe.apply(image)

        th, tw = self.target_size
        oh, ow = image.shape
        scale = min(tw / ow, th / oh) * 0.85
        nw, nh = max(1, int(ow * scale)), max(1, int(oh * scale))

        resized = cv2.resize(image, (nw, nh),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

        canvas = np.zeros((th, tw), dtype=np.uint8)
        yo, xo = (th - nh) // 2, (tw - nw) // 2
        canvas[yo:yo+nh, xo:xo+nw] = resized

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


def train_siamese_epoch(model, loader, criterion, optimizer, device):
    """Train one epoch using Siamese/contrastive approach"""
    model.train()
    total_loss = 0.0
    correct_similar = correct_dissimilar = 0
    total_similar = total_dissimilar = 0

    for batch_idx, (img1, img2, labels) in enumerate(loader):
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)

        optimizer.zero_grad()
        emb1, emb2, distance = model(img1, img2)
        loss = criterion(distance, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        # Calculate accuracy
        with torch.no_grad():
            similarity = model.calculate_similarity(emb1, emb2)
            preds = (similarity > 0.5).float()

            # Similar pairs (label=1)
            similar_mask = labels == 1
            if similar_mask.sum() > 0:
                correct_similar += (preds[similar_mask] == labels[similar_mask]).sum().item()
                total_similar += similar_mask.sum().item()

            # Dissimilar pairs (label=0)
            dissimilar_mask = labels == 0
            if dissimilar_mask.sum() > 0:
                correct_dissimilar += (preds[dissimilar_mask] == labels[dissimilar_mask]).sum().item()
                total_dissimilar += dissimilar_mask.sum().item()

        if (batch_idx + 1) % 20 == 0:
            acc_similar = correct_similar / total_similar if total_similar > 0 else 0
            acc_dissimilar = correct_dissimilar / total_dissimilar if total_dissimilar > 0 else 0
            logger.info(f"  Batch [{batch_idx+1}/{len(loader)}] "
                       f"Loss: {loss.item():.4f} "
                       f"Similar: {acc_similar:.2%} "
                       f"Dissimilar: {acc_dissimilar:.2%}")

    total = total_similar + total_dissimilar
    correct = correct_similar + correct_dissimilar

    return {
        'loss': total_loss / len(loader),
        'accuracy': correct / total if total > 0 else 0,
        'similar_acc': correct_similar / total_similar if total_similar > 0 else 0,
        'dissimilar_acc': correct_dissimilar / total_dissimilar if total_dissimilar > 0 else 0
    }


def validate_siamese(model, loader, criterion, device):
    """Validate Siamese model"""
    model.eval()
    total_loss = 0.0
    all_similarities = []
    all_labels = []

    with torch.no_grad():
        for img1, img2, labels in loader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)

            emb1, emb2, distance = model(img1, img2)
            loss = criterion(distance, labels)
            total_loss += loss.item()

            similarity = model.calculate_similarity(emb1, emb2)
            all_similarities.extend(similarity.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_similarities = np.array(all_similarities)
    all_labels = np.array(all_labels)

    # Calculate metrics
    preds = (all_similarities > 0.5).astype(int)
    accuracy = (preds == all_labels).mean()

    # Per-class metrics
    similar_mask = all_labels == 1
    dissimilar_mask = all_labels == 0

    similar_acc = (preds[similar_mask] == all_labels[similar_mask]).mean() if similar_mask.sum() > 0 else 0
    dissimilar_acc = (preds[dissimilar_mask] == all_labels[dissimilar_mask]).mean() if dissimilar_mask.sum() > 0 else 0

    # Similarity distribution
    similar_sims = all_similarities[similar_mask]
    dissimilar_sims = all_similarities[dissimilar_mask]

    separation = abs(similar_sims.mean() - dissimilar_sims.mean()) if len(similar_sims) > 0 and len(dissimilar_sims) > 0 else 0

    # F1 score
    tp = ((preds == 1) & (all_labels == 1)).sum()
    fp = ((preds == 1) & (all_labels == 0)).sum()
    fn = ((preds == 0) & (all_labels == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'loss': total_loss / len(loader),
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'similar_acc': similar_acc,
        'dissimilar_acc': dissimilar_acc,
        'separation': separation,
        'similar_sim': similar_sims.mean() if len(similar_sims) > 0 else 0,
        'dissimilar_sim': dissimilar_sims.mean() if len(dissimilar_sims) > 0 else 0
    }


def main():
    parser = argparse.ArgumentParser(description='Train ConvNeXt Siamese Network for Signature Verification')
    parser.add_argument('--train-dir', default='data/signatures/train',
                        help='Training data directory')
    parser.add_argument('--val-dir', default='data/signatures/val',
                        help='Validation data directory')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--model-size', default='signature',
                        choices=['signature', 'tiny', 'small', 'base'],
                        help='Model size preset')
    parser.add_argument('--embedding-dim', type=int, default=256,
                        help='Embedding dimension')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    parser.add_argument('--margin', type=float, default=1.0,
                        help='Contrastive loss margin')
    parser.add_argument('--pairs-per-epoch', type=int, default=5000,
                        help='Number of pairs per epoch')
    parser.add_argument('--save-path', default='weights/convnext_siamese.pth',
                        help='Path to save model weights')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience')
    parser.add_argument('--resume', default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("ConvNeXt Siamese Network Training for Signature Verification")
    logger.info("=" * 70)
    logger.info(f"Model size: {args.model_size}")
    logger.info(f"Embedding dim: {args.embedding_dim}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Pairs per epoch: {args.pairs_per_epoch}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Create datasets
    train_data = SignaturePairDataset(
        args.train_dir,
        augment=True,
        is_training=True,
        pairs_per_epoch=args.pairs_per_epoch
    )
    val_data = SignaturePairDataset(
        args.val_dir,
        augment=False,
        is_training=False,
        pairs_per_epoch=args.pairs_per_epoch // 5  # Fewer validation pairs
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Create model
    model = SiameseNetworkConvNeXt(
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        model_size=args.model_size
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")

    # Loss and optimizer
    criterion = ContrastiveLoss(margin=args.margin)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=20,
        T_mult=2,
        eta_min=1e-6
    )

    # Resume from checkpoint
    start_epoch = 1
    best_f1 = 0
    best_acc = 0

    if args.resume and Path(args.resume).exists():
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_f1 = checkpoint.get('val_f1', 0)
        best_acc = checkpoint.get('val_accuracy', 0)
        logger.info(f"Resumed from epoch {start_epoch - 1}, best F1: {best_f1:.4f}")

    patience_counter = 0

    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")
        logger.info("-" * 50)

        start_time = time.time()

        # Regenerate pairs each epoch
        if epoch > start_epoch:
            train_data._generate_pairs()

        train_metrics = train_siamese_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate_siamese(model, val_loader, criterion, device)
        scheduler.step()

        epoch_time = time.time() - start_time

        # Log metrics
        logger.info(f"Train: Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.2%}")
        logger.info(f"       Similar Acc={train_metrics['similar_acc']:.2%}, Dissimilar Acc={train_metrics['dissimilar_acc']:.2%}")
        logger.info(f"Val:   Loss={val_metrics['loss']:.4f}, Acc={val_metrics['accuracy']:.2%}")
        logger.info(f"       F1={val_metrics['f1']:.4f}, Precision={val_metrics['precision']:.4f}, Recall={val_metrics['recall']:.4f}")
        logger.info(f"       Similarity - Similar: {val_metrics['similar_sim']:.4f}, Dissimilar: {val_metrics['dissimilar_sim']:.4f}")
        logger.info(f"       Separation: {val_metrics['separation']:.4f}")
        logger.info(f"       Time: {epoch_time:.1f}s, LR: {scheduler.get_last_lr()[0]:.2e}")

        # Check improvement
        improved = val_metrics['f1'] > best_f1 + 0.001 or val_metrics['accuracy'] > best_acc + 0.005

        if improved:
            best_f1 = max(best_f1, val_metrics['f1'])
            best_acc = max(best_acc, val_metrics['accuracy'])
            patience_counter = 0

            # Save checkpoint
            Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
                'val_separation': val_metrics['separation'],
                'model_size': args.model_size,
                'embedding_dim': args.embedding_dim,
                'architecture': 'convnext_siamese'
            }, args.save_path)
            logger.info(f"✓ Saved best model (F1={best_f1:.4f}, Acc={best_acc:.2%})")
        else:
            patience_counter += 1
            logger.info(f"  No improvement ({patience_counter}/{args.patience})")

            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    logger.info("=" * 70)
    logger.info(f"Training complete!")
    logger.info(f"Best F1: {best_f1:.4f}")
    logger.info(f"Best Accuracy: {best_acc:.2%}")
    logger.info(f"Model saved to: {args.save_path}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

