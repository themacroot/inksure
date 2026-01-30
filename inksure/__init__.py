"""
InkSure - Enterprise Signature Verification System

This package provides two fundamentally different approaches for signature verification:

1. SIAMESE NETWORKS (Pairwise Comparison) - Based on SigNet paper
   - SiameseNetwork (CNN): Fixed 155x220 input
   - SiameseNetworkFCN: Any input size (Fully Convolutional)
   - SiameseNetworkConvNeXt: Modern architecture with larger kernels

   These compare TWO signatures using Euclidean distance/cosine similarity.
   Training uses Contrastive Loss with signature pairs.

2. DaGAM-Trans CLASSIFIER (Single-Image Classification) - Based on DaGAM paper
   - DaGAMClassifier: Binary classifier (genuine vs forged)

   This classifies ONE signature directly as genuine or forged.
   Training uses Cross-Entropy Loss with single labeled signatures.

Reference Papers:
- SigNet: "SigNet: Convolutional Siamese Network for Writer Independent
          Offline Signature Verification" (Dey et al., 2017)
- DaGAM-Trans: "DaGAM-Trans: Dual graph attention module-based transformer
               for offline signature forgery detection" (2025)

Quick Start:
    # For Siamese verification
    from inksure.models import SiameseNetwork, load_siamese_cnn
    model = load_siamese_cnn('weights/signet_trained.pth')
    emb1 = model.get_embedding(signature1)
    emb2 = model.get_embedding(signature2)
    similarity = model.calculate_similarity(emb1, emb2)

    # For DaGAM classification (RECOMMENDED for high-value transactions)
    from inksure.models import SimpleSignatureClassifier, load_simple_classifier
    classifier = load_simple_classifier('weights/simple_classifier.pth')
    prediction, genuine_prob = classifier.predict(signature)
"""

__version__ = "2.0.0"
__author__ = "InkSure Team"

# Expose models at package level for convenience
from .models import (
    # Siamese models
    SiameseNetwork,
    SiameseNetworkFCN,
    SiameseNetworkConvNeXt,
    load_siamese_cnn,
    load_siamese_fcn,
    load_siamese_convnext,
    ContrastiveLoss,
    # Classifiers (for single-image classification)
    SimpleSignatureClassifier,
    load_simple_classifier,
    DaGAMTransPaper,
    load_dagam_paper,
    DaGAMClassifier,
    load_dagam_classifier,
)

# Expose verification components
from .core import (
    SignaturePreprocessor,
    VerificationEngine,
    VerificationResult,
    VerificationStatus,
)

__all__ = [
    # Version info
    '__version__',
    '__author__',
    # Siamese models
    'SiameseNetwork',
    'SiameseNetworkFCN',
    'SiameseNetworkConvNeXt',
    'load_siamese_cnn',
    'load_siamese_fcn',
    'load_siamese_convnext',
    'ContrastiveLoss',
    # Classifiers
    'SimpleSignatureClassifier',
    'load_simple_classifier',
    'DaGAMTransPaper',
    'load_dagam_paper',
    'DaGAMClassifier',
    'load_dagam_classifier',
    # Verification
    'SignaturePreprocessor',
    'VerificationEngine',
    'VerificationResult',
    'VerificationStatus',
]

