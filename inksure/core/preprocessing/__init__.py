"""
Preprocessing modules for InkSure signature verification.

This package contains two separate preprocessing pipelines:
- preprocessing_classification: For classification models (DaGAM, ResNet)
- preprocessing_verification: For verification/Siamese models (SigNet, ConvNeXt)
"""

from .preprocessing_classification import (
    ClassificationPreprocessor,
    DaGAMPreprocessor,
    ResNetPreprocessor,
)

from .preprocessing_verification import (
    VerificationPreprocessor,
    SigNetPreprocessor,
    SigNetCNNPreprocessor,
    SigNetFCNPreprocessor,
    ConvNeXtPreprocessor,
)

# Backward compatibility alias
SignaturePreprocessor = VerificationPreprocessor

__all__ = [
    # Classification
    'ClassificationPreprocessor',
    'DaGAMPreprocessor',
    'ResNetPreprocessor',
    # Verification
    'VerificationPreprocessor',
    'SigNetPreprocessor',
    'SigNetCNNPreprocessor',
    'SigNetFCNPreprocessor',
    'ConvNeXtPreprocessor',
    # Backward compat
    'SignaturePreprocessor',
]
