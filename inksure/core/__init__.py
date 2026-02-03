"""
InkSure Core Module
Contains the core machine learning components

This module provides backward-compatible imports from the new modular structure.

ARCHITECTURE PARADIGMS:

1. Siamese Networks (Pairwise Comparison):
   - SiameseNetwork (CNN): Original SigNet, fixed 155x220 input
   - SiameseNetworkFCN: Fully Convolutional, any input size
   - SiameseNetworkConvNeXt: Modern ConvNeXt-based encoder

   These compare TWO signatures using Euclidean distance/cosine similarity.
   Training: Contrastive Loss with pairs of signatures.
   Inference: Compare test signature embedding against reference embeddings.

2. Single-Image Classifiers:
   - DaGAMClassifier: Binary classifier (genuine vs forged)

   This classifies ONE signature directly as genuine or forged.
   Training: Cross-entropy loss with single images.
   Inference: Classify test signature (optionally verify references too).

Reference Papers:
- SigNet: "SigNet: Convolutional Siamese Network for Writer Independent
          Offline Signature Verification" (Dey et al., 2017)
- DaGAM-Trans: "DaGAM-Trans: Dual graph attention module-based transformer
               for offline signature forgery detection" (2025)
"""

# =============================================================================
# Siamese Models (Pairwise Comparison)
# =============================================================================

from ..models.siamese import (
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

# =============================================================================
# DaGAM Classifier (Single-Image Classification)
# =============================================================================

from ..models.classifier import (
    DaGAMEncoder,
    DaGAMClassifier,
    load_dagam_classifier,
)

# =============================================================================
# Backward Compatibility Aliases
# =============================================================================

# Old loading function names → new names
load_model = load_siamese_cnn
load_model_fcn = load_siamese_fcn
load_model_convnext = load_siamese_convnext

# Save functions (maintain old interface)
def save_model(model, save_path, optimizer=None, epoch=None, metrics=None):
    """Save any Siamese model (backward compatible)."""
    from ..models.siamese.signet_cnn import save_siamese_cnn
    save_siamese_cnn(model, save_path, optimizer, epoch, metrics)

# =============================================================================
# Verification & Forensics
# =============================================================================

from .forensic_features import (
    ForensicFeatureExtractor,
    ForensicFeatures,
    ForensicValidator
)

# =============================================================================
# Preprocessors (Modular Design)
# =============================================================================

# Classification preprocessors (DaGAM, ResNet, etc.)
from .preprocessing.preprocessing_classification import (
    ClassificationPreprocessor,
    DaGAMPreprocessor,
    ResNetPreprocessor,
)

# Verification preprocessors (Siamese networks)
from .preprocessing.preprocessing_verification import (
    VerificationPreprocessor,
    SigNetPreprocessor,
    ConvNeXtPreprocessor,
)

# Backward compatibility alias
SignaturePreprocessor = VerificationPreprocessor

from .verification_engine import (
    VerificationEngine,
    VerificationResult,
    VerificationStatus
)

from .enhanced_verification import (
    EnhancedVerificationEngine,
    EnhancedVerificationResult,
)

# =============================================================================
# Deprecated: SiameseNetworkDaGAM
# =============================================================================

import warnings

class SiameseNetworkDaGAM:
    """
    DEPRECATED: This wrapper incorrectly puts a classifier in Siamese architecture.

    Use DaGAMClassifier instead for the paper's intended approach.

    The DaGAM-Trans paper describes a SINGLE-IMAGE CLASSIFIER, not a Siamese network.
    """
    def __init__(self, *args, **kwargs):
        warnings.warn(
            "SiameseNetworkDaGAM is DEPRECATED and will be removed. "
            "Use DaGAMClassifier instead - it's the paper's intended architecture. "
            "DaGAM classifies single images, it's not a Siamese network!",
            DeprecationWarning,
            stacklevel=2
        )
        # Still create for backward compatibility during transition
        from ..models.classifier import DaGAMClassifier as _DC
        self._classifier = _DC(
            model_size=kwargs.get('model_size', 'base'),
            dropout=kwargs.get('dropout', 0.3)
        )

    def forward_one(self, x):
        """Extract features (deprecated)."""
        return self._classifier.encoder(x)

    def get_embedding(self, img):
        """Get embedding (deprecated) - returns encoder output."""
        import torch
        self._classifier.eval()
        with torch.no_grad():
            if len(img.shape) == 3:
                img = img.unsqueeze(0)
            return self.forward_one(img)

def load_model_dagam(*args, **kwargs):
    """
    DEPRECATED: Load DaGAM Siamese wrapper.

    Use load_dagam_classifier() instead for the paper's approach.
    """
    warnings.warn(
        "load_model_dagam is DEPRECATED. Use load_dagam_classifier() instead. "
        "DaGAM is a single-image classifier, not a Siamese network!",
        DeprecationWarning,
        stacklevel=2
    )
    return SiameseNetworkDaGAM(**kwargs)

# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Siamese models
    'CNNEncoder',
    'CNNEncoderFCN',
    'ConvNeXtEncoder',
    'SiameseNetwork',
    'SiameseNetworkFCN',
    'SiameseNetworkConvNeXt',
    'ContrastiveLoss',

    # Loading functions (new names)
    'load_siamese_cnn',
    'load_siamese_fcn',
    'load_siamese_convnext',

    # Loading functions (old names for backward compat)
    'load_model',
    'load_model_fcn',
    'load_model_convnext',
    'save_model',

    # DaGAM Classifier
    'DaGAMEncoder',
    'DaGAMClassifier',
    'load_dagam_classifier',

    # Deprecated (still exported for compatibility)
    'SiameseNetworkDaGAM',
    'load_model_dagam',

    # Forensics
    'ForensicFeatureExtractor',
    'ForensicFeatures',
    'ForensicValidator',

    # Preprocessing - Classification
    'ClassificationPreprocessor',
    'DaGAMPreprocessor',
    'ResNetPreprocessor',

    # Preprocessing - Verification
    'VerificationPreprocessor',
    'SigNetPreprocessor',
    'ConvNeXtPreprocessor',

    # Backward compatibility alias
    'SignaturePreprocessor',

    # Verification
    'VerificationEngine',
    'VerificationResult',
    'VerificationStatus',
    'EnhancedVerificationEngine',
    'EnhancedVerificationResult',
]

