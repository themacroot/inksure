"""
InkSure Models Module

This module contains two fundamentally different model paradigms:

1. Siamese Networks (pairwise comparison):
   - SigNet CNN: Original SigNet with fixed 155x220 input
   - SigNet FCN: Fully Convolutional, any input size
   - ConvNeXt: Modern architecture with larger receptive fields

   These models compute embeddings for signature pairs and compare them
   using Euclidean distance or cosine similarity. Used for verification
   by comparing a test signature against reference signatures.

2. DaGAM-Trans Classifier (single-image classification):
   - DaGAMClassifier: Binary classifier (genuine vs forged)

   This model takes a SINGLE signature and classifies it directly as
   genuine or forged. This is the paper's intended architecture.

Reference Papers:
- SigNet: "SigNet: Convolutional Siamese Network for Writer Independent
          Offline Signature Verification" (Dey et al., 2017)
- DaGAM-Trans: "DaGAM-Trans: Dual graph attention module-based transformer
               for offline signature forgery detection" (2025)
"""

from .siamese import (
    # Encoders
    CNNEncoder,
    CNNEncoderFCN,
    ConvNeXtEncoder,
    # Siamese Networks
    SiameseNetwork,
    SiameseNetworkFCN,
    SiameseNetworkConvNeXt,
    # Loss
    ContrastiveLoss,
    # Loading functions
    load_siamese_cnn,
    load_siamese_fcn,
    load_siamese_convnext,
)

from .classifier import (
    # Simple Classifier (RECOMMENDED)
    SimpleSignatureClassifier,
    load_simple_classifier,
    # Paper-faithful DaGAM
    DaGAMTransPaper,
    load_dagam_paper,
    build_training_components,
    # Complex DaGAM
    DaGAMEncoder,
    DaGAMClassifier,
    load_dagam_classifier,
)

__all__ = [
    # Siamese models
    'CNNEncoder',
    'CNNEncoderFCN',
    'ConvNeXtEncoder',
    'SiameseNetwork',
    'SiameseNetworkFCN',
    'SiameseNetworkConvNeXt',
    'ContrastiveLoss',
    'load_siamese_cnn',
    'load_siamese_fcn',
    'load_siamese_convnext',
    # Simple Classifier (RECOMMENDED)
    'SimpleSignatureClassifier',
    'load_simple_classifier',
    # Paper-faithful DaGAM
    'DaGAMTransPaper',
    'load_dagam_paper',
    'build_training_components',
    # Complex DaGAM
    'DaGAMEncoder',
    'DaGAMClassifier',
    'load_dagam_classifier',
]

