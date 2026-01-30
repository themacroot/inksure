"""
InkSure Training Module

This module provides training scripts for both model paradigms:

1. Siamese Network Training (ContrastiveLoss):
   - Uses signature PAIRS (anchor, positive/negative)
   - Trains embedding space for similarity comparison
   - For: SigNet CNN, FCN, ConvNeXt

2. DaGAM Classifier Training (CrossEntropyLoss):
   - Uses SINGLE signatures with labels (genuine=1, forged=0)
   - Trains binary classifier directly
   - For: DaGAMClassifier (paper's approach)

Usage:
    # Train Siamese model
    from inksure.training import train_siamese
    train_siamese(model, train_loader, val_loader, ...)

    # Train DaGAM classifier
    from inksure.training import train_classifier
    train_classifier(model, train_loader, val_loader, ...)
"""

from .trainer import (
    # Siamese training
    train_model,
    train_epoch,
    validate,
    evaluate_model,
    # Utility
    set_random_seeds,
    create_data_loaders,
)

from .dataset import (
    SignaturePairDataset,
    SignaturePreprocessorLight,
)

# Re-export ContrastiveLoss from models for convenience
from ..models.siamese import ContrastiveLoss

__all__ = [
    # Training functions
    'train_model',
    'train_epoch',
    'validate',
    'evaluate_model',
    'set_random_seeds',
    'create_data_loaders',
    # Dataset
    'SignaturePairDataset',
    'SignaturePreprocessorLight',
    # Loss
    'ContrastiveLoss',
]

