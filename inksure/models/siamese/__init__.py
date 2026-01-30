"""
Siamese Network Models for Signature Verification

These models use pairwise comparison to verify signatures:
1. Extract embeddings from two signatures
2. Compare embeddings using Euclidean distance or cosine similarity
3. Low distance = same person, high distance = different person/forgery

Based on: "SigNet: Convolutional Siamese Network for Writer Independent
          Offline Signature Verification" (Dey et al., 2017)

Architecture variants:
- SiameseNetwork (CNN): Original SigNet, fixed 155x220 input
- SiameseNetworkFCN: Fully Convolutional, any input size
- SiameseNetworkConvNeXt: Modern architecture with larger receptive fields
"""

from .signet_cnn import (
    CNNEncoder,
    SiameseNetwork,
    load_siamese_cnn,
)

from .signet_fcn import (
    CNNEncoderFCN,
    SiameseNetworkFCN,
    load_siamese_fcn,
)

from .convnext import (
    ConvNeXtEncoder,
    SiameseNetworkConvNeXt,
    load_siamese_convnext,
)

from .loss import ContrastiveLoss

__all__ = [
    # CNN (fixed size)
    'CNNEncoder',
    'SiameseNetwork',
    'load_siamese_cnn',
    # FCN (any size)
    'CNNEncoderFCN',
    'SiameseNetworkFCN',
    'load_siamese_fcn',
    # ConvNeXt
    'ConvNeXtEncoder',
    'SiameseNetworkConvNeXt',
    'load_siamese_convnext',
    # Loss
    'ContrastiveLoss',
]

