"""
Classifier Models for Signature Forgery Detection

Provides three approaches:
1. SimpleSignatureClassifier: ResNet-18 based (recommended, 95%+ accuracy)
2. DaGAMTransPaper: Paper-faithful DaGAM-Trans (simpler, cleaner)
3. DaGAMClassifier: Complex DaGAM implementation (may have training issues)

All are single-image classifiers (NOT Siamese):
- Input: SINGLE signature image
- Output: Binary classification {genuine=1, forged=0}
"""

from .dagam_trans import (
    # Core components
    DaGAMEncoder,
    DaGAMClassifier,
    # Graph attention modules
    GraphAutoencoder,
    GCNLayer,
    MultiLayerGCN,
    GATLayer,
    SpatialGAM,
    ChannelGAM,
    GMSAPool,
    DaGAMBlock,
    # Transformer components
    TransformerSelfAttention,
    TransformerEncoderBlock,
    PatchEmbedding,
    # Loading function
    load_dagam_classifier,
)

from .dagam_paper import (
    DaGAMTransPaper,
    load_dagam_paper,
    build_training_components,
)

from .simple_classifier import (
    SimpleSignatureClassifier,
    load_simple_classifier,
)

__all__ = [
    # Simple Classifier (RECOMMENDED - 95%+ accuracy)
    'SimpleSignatureClassifier',
    'load_simple_classifier',
    # Paper-faithful DaGAM (simpler, cleaner implementation)
    'DaGAMTransPaper',
    'load_dagam_paper',
    'build_training_components',
    # Complex DaGAM Classifier (may have training issues)
    'DaGAMEncoder',
    'DaGAMClassifier',
    'load_dagam_classifier',
    # Graph components (for advanced users)
    'GraphAutoencoder',
    'GCNLayer',
    'MultiLayerGCN',
    'GATLayer',
    'SpatialGAM',
    'ChannelGAM',
    'GMSAPool',
    'DaGAMBlock',
    # Transformer components
    'TransformerSelfAttention',
    'TransformerEncoderBlock',
    'PatchEmbedding',
]

