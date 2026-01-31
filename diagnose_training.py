#!/usr/bin/env python3
"""
Diagnostic script for DaGAM training issues.
Analyzes preprocessing, data quality, and model gradient flow.
"""
import sys
import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
import random

sys.path.insert(0, str(Path(__file__).parent))

from train_dagam_paper import SignatureDataset
from inksure.models.classifier import DaGAMTransPaper


def analyze_images():
    """Analyze raw images to check for bias or issues."""
    print("\n" + "="*60)
    print("IMAGE ANALYSIS")
    print("="*60)

    train_dir = Path("data/signatures/train")

    genuine_stats = {'sizes': [], 'means': [], 'stds': [], 'file_sizes': []}
    forged_stats = {'sizes': [], 'means': [], 'stds': [], 'file_sizes': []}

    # Sample some images
    persons = sorted([d for d in train_dir.iterdir() if d.is_dir()])[:10]

    for person_dir in persons:
        for sig_path in person_dir.glob("genuine_*.png"):
            img = cv2.imread(str(sig_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                genuine_stats['sizes'].append(img.shape)
                genuine_stats['means'].append(img.mean())
                genuine_stats['stds'].append(img.std())
                genuine_stats['file_sizes'].append(sig_path.stat().st_size)

        for sig_path in person_dir.glob("forged_*.png"):
            img = cv2.imread(str(sig_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                forged_stats['sizes'].append(img.shape)
                forged_stats['means'].append(img.mean())
                forged_stats['stds'].append(img.std())
                forged_stats['file_sizes'].append(sig_path.stat().st_size)

    print(f"\nGenuine samples: {len(genuine_stats['sizes'])}")
    print(f"  Mean pixel value: {np.mean(genuine_stats['means']):.2f}")
    print(f"  Std pixel value: {np.mean(genuine_stats['stds']):.2f}")
    print(f"  Mean file size: {np.mean(genuine_stats['file_sizes'])/1024:.1f} KB")
    print(f"  Image sizes: {set(genuine_stats['sizes'][:5])}")

    print(f"\nForged samples: {len(forged_stats['sizes'])}")
    print(f"  Mean pixel value: {np.mean(forged_stats['means']):.2f}")
    print(f"  Std pixel value: {np.mean(forged_stats['stds']):.2f}")
    print(f"  Mean file size: {np.mean(forged_stats['file_sizes'])/1024:.1f} KB")
    print(f"  Image sizes: {set(forged_stats['sizes'][:5])}")

    # Check for bias
    mean_diff = abs(np.mean(genuine_stats['means']) - np.mean(forged_stats['means']))
    print(f"\n⚠️ Mean pixel difference: {mean_diff:.2f}")
    if mean_diff > 10:
        print("  → POTENTIAL BIAS: Genuine and forged have different brightness!")

    size_ratio = np.mean(genuine_stats['file_sizes']) / np.mean(forged_stats['file_sizes'])
    print(f"⚠️ File size ratio (genuine/forged): {size_ratio:.2f}x")
    if size_ratio > 1.5:
        print("  → POTENTIAL BIAS: Genuine images are significantly larger (more detail)!")

    return genuine_stats, forged_stats


def analyze_preprocessing():
    """Analyze preprocessed images."""
    print("\n" + "="*60)
    print("PREPROCESSING ANALYSIS")
    print("="*60)

    dataset = SignatureDataset("data/signatures/train", augment=False, is_training=False)

    genuine_processed = []
    forged_processed = []

    # Sample 50 of each
    for i in range(len(dataset)):
        img, label = dataset[i]
        if label == 1 and len(genuine_processed) < 50:
            genuine_processed.append(img.numpy().squeeze())
        elif label == 0 and len(forged_processed) < 50:
            forged_processed.append(img.numpy().squeeze())

        if len(genuine_processed) >= 50 and len(forged_processed) >= 50:
            break

    genuine_arr = np.array(genuine_processed)
    forged_arr = np.array(forged_processed)

    print(f"\nProcessed Genuine (n={len(genuine_processed)}):")
    print(f"  Mean: {genuine_arr.mean():.4f}")
    print(f"  Std: {genuine_arr.std():.4f}")
    print(f"  Min: {genuine_arr.min():.4f}")
    print(f"  Max: {genuine_arr.max():.4f}")

    print(f"\nProcessed Forged (n={len(forged_processed)}):")
    print(f"  Mean: {forged_arr.mean():.4f}")
    print(f"  Std: {forged_arr.std():.4f}")
    print(f"  Min: {forged_arr.min():.4f}")
    print(f"  Max: {forged_arr.max():.4f}")

    # Compute class separability
    genuine_flat = genuine_arr.flatten()
    forged_flat = forged_arr.flatten()

    print(f"\n⚠️ Class Statistics:")
    print(f"  Genuine pixel mean: {genuine_arr.mean():.4f} ± {genuine_arr.std(axis=0).mean():.4f}")
    print(f"  Forged pixel mean: {forged_arr.mean():.4f} ± {forged_arr.std(axis=0).mean():.4f}")

    mean_diff = abs(genuine_arr.mean() - forged_arr.mean())
    print(f"  Pixel mean difference: {mean_diff:.4f}")

    if mean_diff < 0.05:
        print("  → PROBLEM: Classes have nearly identical pixel distributions!")
        print("  → Model cannot distinguish based on raw pixel statistics")

    # Save visualization
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    fig.suptitle("Preprocessing Analysis: Top=Genuine, Bottom=Forged")

    for i in range(5):
        axes[0, i].imshow(genuine_processed[i], cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f"Genuine {i+1}")
        axes[0, i].axis('off')

        axes[1, i].hist(genuine_processed[i].flatten(), bins=50, color='blue', alpha=0.7)
        axes[1, i].set_xlim(0, 1)
        axes[1, i].set_title(f"Hist G{i+1}")

        axes[2, i].imshow(forged_processed[i], cmap='gray', vmin=0, vmax=1)
        axes[2, i].set_title(f"Forged {i+1}")
        axes[2, i].axis('off')

        axes[3, i].hist(forged_processed[i].flatten(), bins=50, color='red', alpha=0.7)
        axes[3, i].set_xlim(0, 1)
        axes[3, i].set_title(f"Hist F{i+1}")

    plt.tight_layout()
    plt.savefig("logs/preprocessing_diagnosis.png", dpi=150)
    print(f"\n✓ Saved visualization to logs/preprocessing_diagnosis.png")

    return genuine_processed, forged_processed


def analyze_model_gradients():
    """Check if gradients flow properly through the model."""
    print("\n" + "="*60)
    print("MODEL GRADIENT ANALYSIS")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DaGAMTransPaper(model_size='base', dropout=0.1).to(device)

    # Create dummy batch
    x = torch.randn(4, 1, 224, 224).to(device)
    y = torch.tensor([0, 1, 0, 1]).to(device)

    criterion = nn.CrossEntropyLoss()

    # Forward pass
    model.train()
    logits = model(x)
    loss = criterion(logits, y)

    print(f"\nOutput statistics:")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Logits mean: {logits.mean().item():.4f}")
    print(f"  Logits std: {logits.std().item():.4f}")
    print(f"  Loss: {loss.item():.4f}")

    # Backward pass
    loss.backward()

    # Check gradients
    print(f"\nGradient statistics:")
    grad_norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            grad_norms[name] = grad_norm

    # Group by module
    encoder_grads = [v for k, v in grad_norms.items() if 'encoder' in k]
    head_grads = [v for k, v in grad_norms.items() if 'head' in k]

    print(f"  Encoder gradient mean: {np.mean(encoder_grads):.6f}")
    print(f"  Head gradient mean: {np.mean(head_grads):.6f}")

    # Check for vanishing gradients
    small_grads = [k for k, v in grad_norms.items() if v < 1e-6]
    if small_grads:
        print(f"\n⚠️ WARNING: {len(small_grads)} layers have very small gradients!")
        print(f"  Examples: {small_grads[:3]}")

    # Check for exploding gradients
    large_grads = [k for k, v in grad_norms.items() if v > 100]
    if large_grads:
        print(f"\n⚠️ WARNING: {len(large_grads)} layers have very large gradients!")
        print(f"  Examples: {large_grads[:3]}")


def analyze_class_balance():
    """Check class balance in dataset."""
    print("\n" + "="*60)
    print("CLASS BALANCE ANALYSIS")
    print("="*60)

    train_data = SignatureDataset("data/signatures/train", augment=False, is_training=False)
    val_data = SignatureDataset("data/signatures/val", augment=False, is_training=False)

    train_labels = [s['label'] for s in train_data.samples]
    val_labels = [s['label'] for s in val_data.samples]

    print(f"\nTraining set:")
    print(f"  Genuine (1): {sum(train_labels)}")
    print(f"  Forged (0): {len(train_labels) - sum(train_labels)}")
    print(f"  Ratio: {sum(train_labels) / (len(train_labels) - sum(train_labels)):.2f}")

    print(f"\nValidation set:")
    print(f"  Genuine (1): {sum(val_labels)}")
    print(f"  Forged (0): {len(val_labels) - sum(val_labels)}")
    print(f"  Ratio: {sum(val_labels) / (len(val_labels) - sum(val_labels)):.2f}")


def analyze_signature_content():
    """Check the actual signature content after preprocessing."""
    print("\n" + "="*60)
    print("SIGNATURE CONTENT ANALYSIS")
    print("="*60)

    dataset = SignatureDataset("data/signatures/train", augment=False, is_training=False)

    genuine_ink = []
    forged_ink = []

    # Measure "ink coverage" - how much of the image is dark
    for i in range(min(200, len(dataset))):
        img, label = dataset[i]
        img_np = img.numpy().squeeze()

        # Count pixels darker than 0.5 (ink)
        ink_ratio = (img_np < 0.5).mean()

        if label == 1:
            genuine_ink.append(ink_ratio)
        else:
            forged_ink.append(ink_ratio)

    print(f"\nInk coverage (pixels < 0.5):")
    print(f"  Genuine: {np.mean(genuine_ink):.4f} ± {np.std(genuine_ink):.4f}")
    print(f"  Forged: {np.mean(forged_ink):.4f} ± {np.std(forged_ink):.4f}")

    if abs(np.mean(genuine_ink) - np.mean(forged_ink)) < 0.01:
        print("  → PROBLEM: Very similar ink coverage between classes!")


def test_mini_training():
    """Test if model can overfit on a tiny dataset."""
    print("\n" + "="*60)
    print("OVERFITTING TEST (can the model learn at all?)")
    print("="*60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create tiny dataset with just 8 samples
    dataset = SignatureDataset("data/signatures/train", augment=False, is_training=False)

    # Get 4 genuine and 4 forged
    samples = []
    genuine_count = forged_count = 0
    for i in range(len(dataset)):
        img, label = dataset[i]
        if label == 1 and genuine_count < 4:
            samples.append((img, label))
            genuine_count += 1
        elif label == 0 and forged_count < 4:
            samples.append((img, label))
            forged_count += 1
        if genuine_count >= 4 and forged_count >= 4:
            break

    images = torch.stack([s[0] for s in samples]).to(device)
    labels = torch.tensor([s[1] for s in samples]).to(device)

    print(f"Mini dataset: {images.shape}")
    print(f"Labels: {labels.tolist()}")

    # Create small model
    model = DaGAMTransPaper(model_size='small', dropout=0.0).to(device)  # No dropout for overfit test
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\nTraining on 8 samples for 50 steps...")
    model.train()

    for step in range(50):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean()

        if (step + 1) % 10 == 0:
            print(f"  Step {step+1}: Loss={loss.item():.4f}, Acc={acc.item():.2%}")

    final_preds = model(images).argmax(dim=1)
    final_acc = (final_preds == labels).float().mean()

    if final_acc < 0.9:
        print(f"\n⚠️ CRITICAL: Model cannot overfit on 8 samples! Acc={final_acc:.2%}")
        print("  → This indicates a fundamental architecture or data problem!")
    else:
        print(f"\n✓ Model can overfit on small data. Final Acc={final_acc:.2%}")


def main():
    print("="*60)
    print("DaGAM TRAINING DIAGNOSIS")
    print("="*60)

    Path("logs").mkdir(exist_ok=True)

    # Run all analyses
    analyze_images()
    analyze_preprocessing()
    analyze_class_balance()
    analyze_signature_content()
    analyze_model_gradients()
    test_mini_training()

    print("\n" + "="*60)
    print("DIAGNOSIS COMPLETE")
    print("="*60)
    print("\nKey things to check:")
    print("1. logs/preprocessing_diagnosis.png - visual comparison")
    print("2. Class statistics - are genuine/forged distinguishable?")
    print("3. Overfitting test - can model learn at all?")


if __name__ == "__main__":
    main()

